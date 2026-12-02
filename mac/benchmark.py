"""Offline macOS/ARM64 WAV benchmark using the existing projected model.

No model downloads, no network, no additional quantization. Streaming schedule
is an offline accelerated replay of the Android prefix policy, not live input.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
import wave

import numpy as np
import onnxruntime as ort

MANIFEST = "155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107"
REFERENCE_PCM = "c97190975ee8d73932af558bbcaf7e827dcbca39cf65acbb295a06993eef26c8"
REFERENCE_TOKENS = "f73e7b07c17786a921f097ddbab2fd8afdb15ce8156bfdb60160544882cd4aba"
ENC, PROJ, DEC, UNIT, VOC = ("encoder.int8.onnx", "decoder.source-projections.onnx",
                              "decoder.cached-step.onnx", "units.onnx", "vocoder.onnx")
GRAPHS = (ENC, PROJ, DEC, UNIT, VOC)
REQUIRED = set(GRAPHS) | {"tokenizer.json", "decoder.incremental.meta.json"}
RATE = 16000

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

DECODER_POW_FOLD_VERSION = "pchoose-64-neg-half-to-0.125-fp16-v1"

def decoder_pow_patch_info(directory, expected, actual):
    path=Path(directory)/"decoder.cached-step.powfold.json"
    if not path.is_file():return None
    try:info=json.loads(path.read_text())
    except Exception:return None
    if (info.get("version")!=DECODER_POW_FOLD_VERSION or
        info.get("model_manifest_sha256")!=MANIFEST or
        info.get("source_sha256")!=expected or
        info.get("patched_sha256")!=actual or
        info.get("folded_nodes")!=24 or
        info.get("constant_value_fp16")!=0.125):
        return None
    return info

def verify_model(directory, allow_decoder_pow_fold=False):
    directory = Path(directory)
    manifest = directory / "sha256.json"
    if manifest.stat().st_size > 8*1024*1024 or digest(manifest) != MANIFEST:
        raise ValueError("Expected the ORIGINAL projected FP16 model manifest (not the older incremental or tied INT8 package)")
    hashes = json.loads(manifest.read_text())
    if not REQUIRED.issubset(hashes):
        raise ValueError("Missing required projected model files")
    for name, expected in hashes.items():
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,240}", name) or name in (".", ".."):
            raise ValueError("Unsafe model path")
        p = directory / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("Model integrity check failed: " + name)
        actual=digest(p)
        if actual != expected:
            patch=decoder_pow_patch_info(directory,expected,actual) if name==DEC and allow_decoder_pow_fold else None
            if patch is None:
                raise ValueError("Model integrity check failed: " + name)
    return MANIFEST

def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (1, 2, RATE, "NONE"):
            raise ValueError("Use mono 16 kHz signed 16-bit PCM WAV")
        n = f.getnframes()
        if not RATE <= n <= 30*RATE:
            raise ValueError("Use 1–30 seconds for this initial benchmark")
        raw = f.readframes(n)
        if len(raw) != n*2:
            raise ValueError("Truncated WAV")
    return np.frombuffer(raw, dtype="<i2"), hashlib.sha256(raw).hexdigest()

def filterbank(pcm):
    """Equivalent to Android StreamingFbank, float64 frontend -> float32."""
    if len(pcm) < 400:
        return np.empty((0,80), np.float32)
    x = np.lib.stride_tricks.sliding_window_view(pcm,400)[::160].astype(np.float64)
    x -= x.mean(axis=1,keepdims=True)
    previous = np.concatenate((x[:,:1],x[:,:-1]),axis=1)
    window = (0.5-0.5*np.cos(2*np.pi*np.arange(400)/399))**0.85
    spectrum = np.fft.rfft((x-0.97*previous)*window,n=512,axis=1)
    power = spectrum.real**2+spectrum.imag**2
    mel = lambda v:1127*np.log1p(v/700)
    points = np.linspace(mel(20),mel(8000),82)
    bins = mel(np.arange(257)*RATE/512)
    weights = np.maximum(0,np.minimum((bins[None,:]-points[:-2,None])/(points[1:-1,None]-points[:-2,None]),
                                     (points[2:,None]-bins[None,:])/(points[2:,None]-points[1:-1,None])))
    return np.log(np.maximum(power @ weights.T,np.finfo(np.float32).eps)).astype(np.float32)

def append_filterbank_frames(features, pcm, seen, consumed, count):
    """Write only newly available filterbank frames into a preallocated buffer."""
    if count <= seen:
        return seen
    if count > len(features):
        raise ValueError("Filterbank frame capacity exceeded")
    new = filterbank(pcm[seen*160:consumed])[:count-seen]
    if len(new) != count-seen:
        raise ValueError("Filterbank schedule mismatch")
    features[seen:count] = new
    return count


def schedule(n,interval):
    previous = 0
    for consumed in range(5120,n+5120,5120):
        consumed = min(consumed,n)
        count = max(0, (consumed-400)//160+1)&~1
        if interval and count >= 192 and count-previous >= interval:
            yield consumed,count,False
            previous = count
    count = max(0,(n-400)//160+1)&~1
    if count>=2:
        yield n,count,True

def map_chars(tokens,meta):
    table=meta["table"]; chars=[]; lengths=[0]*len(tokens)
    for i in range(2,len(tokens)):
        token=tokens[i]
        if token in (meta["eos"],meta["pad"]):break
        ids,punc,space=table[token]; n=len(ids)
        if token!=meta["unk"]:
            if punc and i+1<len(tokens) and table[tokens[i+1]][2]:n+=1
            elif i>2 and table[tokens[i-1]][1] and space:n-=1
        lengths[i-1]=n;chars.extend(ids)
    if sum(lengths)!=len(chars) or min(lengths)<0:raise ValueError("character mapping alignment")
    return np.asarray([chars],np.int64),np.asarray([lengths],np.int64)

def finite(*values):
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("Nonfinite model output")

def token_hash(tokens):
    return hashlib.sha256(np.asarray(tokens,dtype="<i8").tobytes()).hexdigest()

def rss_peak():
    x=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return x/(1024*1024 if sys.platform=="darwin" else 1024)

def emit(*args):
    print(*args,flush=True)

def count_provider_nodes(profiles, model, provider):
    """Count actual ORT node-kernel events assigned to a named execution provider."""
    return sum(int(value[0]) for key,value in profiles.get(model,{}).items()
               if key.split("/",1)[0] == provider)

def mlx_targets(provider):
    if provider=="mlx-decoder":return (DEC,)
    if provider=="mlx-text":return (PROJ,DEC)
    if provider=="mlx-floating":return (PROJ,DEC,UNIT,VOC)
    return ()

def coreml_targets(provider):
    if provider=="cpu" or mlx_targets(provider):return ()
    if provider=="coreml-encoder":return (ENC,)
    if provider=="coreml-decoder":return (DEC,)
    if provider=="coreml-synthesis":return (UNIT,VOC)
    raise ValueError("unknown Core ML target profile")

def trace_limit_reached(calls,limit):
    return limit>0 and calls>=limit

def parse_trace_models(value):
    if not value:return ()
    names=tuple(x.strip() for x in value.split(",") if x.strip())
    if not names or len(set(names))!=len(names) or any(x not in GRAPHS for x in names):
        raise argparse.ArgumentTypeError("trace models must be unique model filenames from the package")
    return names

class Sessions:
    def __init__(self, directory, args, output, stage):
        self.directory=directory;self.args=args;self.output=output;self.stage=stage
        self.loaded={}; self.placement={}; self.provider_options={}; self.profiles={}; self.load_log={}
        self.coreml_errors={}; self.trace_calls={}; self.trace_finished=set()
        self.coreml_target_models=coreml_targets(args.provider)
        self.mlx_target_models=mlx_targets(args.provider)
        if args.trace_models and not args.trace:raise ValueError("--trace-models requires --trace")
        if args.trace_first_calls<0 or (args.trace_first_calls and not args.trace):
            raise ValueError("--trace-first-calls requires --trace and a nonnegative count")
        self.trace_models=set(args.trace_models or (GRAPHS if args.trace else ()))
        self.thread_pool_mode="per-session"
        if args.lifecycle=="persistent":
            setter=getattr(ort,"set_global_thread_pool_sizes",None)
            if not callable(setter):
                raise RuntimeError("This ONNX Runtime build lacks the shared global thread-pool API")
            setter(args.threads,1)
            self.thread_pool_mode="shared-global"
        if self.mlx_target_models:
            import onnxruntime_ep_mlx
            onnxruntime_ep_mlx.register_execution_provider_library()
    def open(self,name):
        if name in self.loaded:return self.loaded[name]
        t=time.perf_counter()
        opts=ort.SessionOptions()
        if self.thread_pool_mode=="shared-global":
            if not hasattr(opts,"use_per_session_threads"):
                raise RuntimeError("ONNX Runtime SessionOptions lacks use_per_session_threads")
            opts.use_per_session_threads=False
        else:
            opts.intra_op_num_threads=self.args.threads
            opts.inter_op_num_threads=1
        if self.args.quiet and self.thread_pool_mode=="per-session":
            opts.add_session_config_entry("session.intra_op.allow_spinning","0")
            opts.add_session_config_entry("session.inter_op.allow_spinning","0")
        elif self.args.quiet:
            emit("Warning: --quiet does not apply to the shared global thread pool; use staged lifecycle for quiet mode")
        if name in self.trace_models:
            opts.enable_profiling=True
            opts.profile_file_prefix=str(self.output/("ort-"+name))
        providers=["CPUExecutionProvider"]
        wants_coreml=name in self.coreml_target_models
        if wants_coreml:
            if "CoreMLExecutionProvider" not in ort.get_available_providers():
                self.coreml_errors[name]="CoreML EP not available in this build"
            else:
                providers=[("CoreMLExecutionProvider",{
                    "ModelFormat":"MLProgram","MLComputeUnits":self.args.compute_units,
                    "RequireStaticInputShapes":"0"}),"CPUExecutionProvider"]
        wants_mlx=name in self.mlx_target_models
        if wants_mlx:providers=["MLXExecutionProvider","CPUExecutionProvider"]
        emit("Loading",name)
        try:
            s=ort.InferenceSession(str(self.directory/name),opts,providers=providers)
        except Exception as exc:
            if not wants_coreml:raise
            self.coreml_errors[name]=str(exc)
            emit("CoreML session creation failed; retrying this graph on CPU:",name,exc)
            s=ort.InferenceSession(str(self.directory/name),opts,providers=["CPUExecutionProvider"])
        s.disable_fallback()
        if wants_mlx and "MLXExecutionProvider" not in s.get_providers():
            raise RuntimeError(f"MLX session did not register the requested provider: {name}")
        if wants_coreml and "CoreMLExecutionProvider" not in s.get_providers():
            self.coreml_errors.setdefault(name,"CoreML EP was not registered on the created session")
        self.loaded[name]=s; self.placement[name]=s.get_providers()
        try:self.provider_options[name]=s.get_provider_options()
        except Exception:self.provider_options[name]={}
        elapsed=time.perf_counter()-t
        self.stage["session_load"]+=elapsed
        self.load_log[name]=elapsed
        emit(f"Loaded {name}: {elapsed:.3f}s; peak RSS {rss_peak():.0f} MiB; {s.get_providers()}")
        return s
    def finish_trace(self,name):
        if name not in self.trace_models or name in self.trace_finished:return
        s=self.loaded.get(name)
        if s is None:return
        path=Path(s.end_profiling())
        events=json.loads(path.read_text()); counts={}
        for e in events:
            if e.get("cat")!="Node" or not e.get("name","").endswith("_kernel_time"):continue
            a=e.get("args",{}); key=a.get("provider","unknown")+"/"+a.get("op_name","unknown")
            row=counts.setdefault(key,[0,0]);row[0]+=1;row[1]+=e.get("dur",0)
        self.profiles[name]=counts
        self.trace_finished.add(name)
        del events
        # Keep the raw trace on disk for detailed inspection.
    def after_run(self,name):
        if name not in self.trace_models or name in self.trace_finished:return
        self.trace_calls[name]=self.trace_calls.get(name,0)+1
        if trace_limit_reached(self.trace_calls[name],self.args.trace_first_calls):
            self.finish_trace(name)
    def close(self,name):
        if name not in self.loaded:return
        t=time.perf_counter()
        if name in self.trace_models:self.finish_trace(name)
        s=self.loaded.pop(name)
        del s
        self.stage["session_release"]+=time.perf_counter()-t
    def close_all(self):
        for name in list(self.loaded):self.close(name)

class Decoder:
    def __init__(self,s,meta,encoded,projected,after_run=None):
        self.s=s;self.meta=meta;self.encoded=encoded;self.projected=projected;self.after_run=after_run
        self.inputs={x.name for x in s.get_inputs()}
        self.caches=[np.empty((1,int(meta["heads"]),0,int(meta["head_dim"])),np.float32)
                     for _ in meta["past_names"]]
        self.rows=[]
    def step(self,ids,position):
        feeds={"tokens":np.asarray([ids],np.int64),"encoded":self.encoded,
               "position":np.asarray([position],np.int64)}
        feeds.update(zip(self.meta["past_names"],self.caches));feeds.update(self.projected)
        if not self.inputs.issubset(feeds):raise ValueError("Decoder input interface mismatch")
        values=self.s.run(self.meta["output_names"],{k:v for k,v in feeds.items() if k in self.inputs})
        if self.after_run:self.after_run()
        logits,features,choose=values[:3];self.caches=values[3:]
        finite(logits,features,choose)
        p=float(np.min(choose[...,-1,-1]))
        if not 0<=p<=1:raise ValueError("Invalid decoder decision")
        self.rows.extend(features[0])
        return int(logits[0,-1].argmax()),p

def prefix_timeline(updates,input_seconds):
    """Serial paced-arrival estimate from offline measured update durations.

    Not live capture/playback; sessions are assumed already loaded, and
    each queued update runs in order without skipping or coalescing.
    """
    finish=0.;first=None;early=None;max_wait=0.
    committed_units=sum(len(u.get("new_unit_ids",())) for u in updates)
    vocoder_units=sum(len(u.get("new_vocoder_unit_ids",())) for u in updates)
    for update in updates:
        arrival=update["source_samples"]/RATE
        start=max(finish,arrival)
        max_wait=max(max_wait,start-arrival)
        finish=start+update["processing_seconds"]
        update["estimated_start_seconds"]=start
        update["estimated_finish_seconds"]=finish
        if update["new_audio_samples"] and first is None:
            first=finish
            early=not update["finished"] and arrival<input_seconds and finish<input_seconds
    return {"scope":"Estimated serial paced arrival, sessions already loaded; not live playback",
            "estimated_first_audio_seconds":first,"estimated_first_audio_before_eof":early,
            "estimated_final_finish_seconds":finish,"estimated_post_eof_tail_seconds":max(0.,finish-input_seconds),
            "max_estimated_queue_wait_seconds":max_wait,"committed_acoustic_units":committed_units,
            "vocoder_acoustic_units":vocoder_units,"updates":updates}

def run(args,resident=None):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if getattr(args,"capture_prefix_fixture",False) and not getattr(args,"prefix_timeline",False):
        raise ValueError("Prefix fixture capture requires --prefix-timeline")
    if getattr(args,"prefix_timeline",False) and (args.schedule==0 or args.lifecycle!="persistent" or args.trace):
        raise ValueError("Prefix timeline requires persistent nonzero schedule with tracing off")
    if resident is not None and (args.lifecycle!="persistent" or args.trace or args.schedule!=0):
        raise ValueError("Resident diagnostic requires persistent EOF-only untraced sessions")
    if args.lifecycle=="staged" and args.schedule!=0:
        raise ValueError("Staged lifecycle is EOF-only")
    if args.trace and args.lifecycle=="staged":
        raise ValueError("Tracing requires persistent sessions")
    if args.require_coreml_placement:
        targets=coreml_targets(args.provider)
        traced=set(args.trace_models or (GRAPHS if args.trace else ()))
        if not targets or not traced.issuperset(targets):
            raise ValueError("Core ML placement verification requires tracing every targeted graph")
    directory=Path(args.model).resolve()
    emit("Verifying exact projected model SHA-256 files...")
    t=time.perf_counter();model_hash=verify_model(directory,allow_decoder_pow_fold=args.allow_decoder_pow_fold);verify_seconds=time.perf_counter()-t
    hashes=json.loads((directory/"sha256.json").read_text())
    decoder_patch=decoder_pow_patch_info(directory,hashes[DEC],digest(directory/DEC))
    if args.allow_decoder_pow_fold and decoder_patch is None:
        raise ValueError("--allow-decoder-pow-fold requires the verified experimental decoder patch")
    pcm,pcm_hash=read_wav(args.wav);duration=len(pcm)/RATE
    meta=json.loads((directory/"tokenizer.json").read_text())
    dm=json.loads((directory/"decoder.incremental.meta.json").read_text())
    tokens=list(meta["prefix"]);prefix_count=len(tokens)
    stage={k:0.0 for k in ("filterbank","encoder","source_projections","decoder_prefill","decoder_steps","decoder_comma","units","vocoder","session_load","session_release")}
    reused=False
    if resident is not None:
        key=(str(directory),model_hash,args.provider,args.threads,args.quiet,args.compute_units,decoder_patch)
        if "sessions" in resident:
            if resident["key"]!=key:raise ValueError("Resident model or runtime configuration changed")
            sessions=resident["sessions"]
            if set(sessions.loaded)!=set(GRAPHS):raise RuntimeError("Incomplete resident sessions")
            sessions.stage=stage;sessions.output=out;reused=True
        else:
            sessions=Sessions(directory,args,out,stage)
            resident.update(sessions=sessions,key=key)
    else:
        sessions=Sessions(directory,args,out,stage)
    timeline_enabled=getattr(args,"prefix_timeline",False)
    capture_unit=getattr(args,"capture_unit_fixture",False)
    if capture_unit and args.schedule!=0:raise ValueError("Unit fixture capture requires EOF-only")
    unit_fixture=None;prefix_fixture=None
    waves=[];unit_count=0;unit_ids=[];vocoder_unit_ids=[];duration_start=0;first=None;final_eos=False;encoder_calls=0;decoder_calls=0
    initial_load=0.;compute=0.;close=0.;decisions=[]
    updates=[];pending=None;sample_count=0
    def finish_update(now):
        if pending is None:return
        update,started,previous_stage,previous_samples,previous_units,previous_vocoder_units,previous_tokens=pending
        update.update(processing_seconds=now-started,new_audio_samples=sample_count-previous_samples,
                      new_unit_ids=unit_ids[previous_units:],new_vocoder_unit_ids=vocoder_unit_ids[previous_vocoder_units:],
                      new_token_ids=tokens[previous_tokens:],
                      stage_seconds={k:stage[k]-previous_stage[k] for k in stage})
        updates.append(update)
    start=time.perf_counter()
    try:
        if args.lifecycle=="persistent":
            for name in GRAPHS:sessions.open(name)
        initial_load=time.perf_counter()-start
        stage["session_load"]=0.
        begin=time.perf_counter()
        # Preallocate once: repeated prefix replay still re-encodes the
        # growing source context, but does not repeatedly concatenate/copy
        # all previously computed frontend frames.
        frame_capacity=max(0,(len(pcm)-400)//160+1)&~1
        features=np.empty((frame_capacity,80),np.float32); seen=0
        for consumed,count,finished in schedule(len(pcm),args.schedule):
            if timeline_enabled:
                finish_update(time.perf_counter())
                pending=({"source_samples":consumed,"frames":count,"finished":finished},
                         time.perf_counter(),dict(stage),sample_count,len(unit_ids),len(vocoder_unit_ids),len(tokens))
            t=time.perf_counter()
            # Each frame starts at 160*n; retain only new frames, including
            # the 240-sample overlap. Never recompute an already seen frame.
            seen=append_filterbank_frames(features,pcm,seen,consumed,count)
            stage["filterbank"]+=time.perf_counter()-t
            emit(f"Source {consumed/RATE:.2f}/{duration:.2f}s, EOF={finished}")
            e=sessions.open(ENC);t=time.perf_counter()
            encoded=e.run(["encoded"],{"fbank":features[None,:count,:]})[0]
            sessions.after_run(ENC)
            finite(encoded);stage["encoder"]+=time.perf_counter()-t;encoder_calls+=1
            del e
            if args.lifecycle=="staged":sessions.close(ENC)
            p=sessions.open(PROJ);t=time.perf_counter()
            names=[o.name for o in p.get_outputs()]
            projected=dict(zip(names,p.run(names,{"encoded":encoded})))
            sessions.after_run(PROJ)
            stage["source_projections"]+=time.perf_counter()-t;del p
            if args.lifecycle=="staged":sessions.close(PROJ)
            d=Decoder(sessions.open(DEC),dm,encoded,projected,after_run=lambda:sessions.after_run(DEC))
            old=len(tokens);t=time.perf_counter()
            tok,prob=d.step(tokens,0);stage["decoder_prefill"]+=time.perf_counter()-t;decoder_calls+=1
            decisions.append({"source_samples":consumed,"finished":finished,"prefix_tokens":old,"token":tok,"p_choose":prob})
            for _ in range(101 if finished and args.schedule==0 else 50):
                if tok==meta["eos"] or (not finished and prob<0.5):break
                if len(tokens)-prefix_count>=100:raise ValueError("100-token experimental context limit")
                tokens.append(tok);t=time.perf_counter()
                tok,prob=d.step([tok],len(tokens)-1);stage["decoder_steps"]+=time.perf_counter()-t;decoder_calls+=1
            if finished:final_eos=tok==meta["eos"]
            synth=None
            if len(tokens)-prefix_count>=2 and (finished or len(tokens)>old):
                chars,lengths=map_chars(tokens+[meta["comma"]],meta)
                if chars.size:
                    t=time.perf_counter();d.step([meta["comma"]],len(tokens))
                    stage["decoder_comma"]+=time.perf_counter()-t;decoder_calls+=1
                    synth=np.asarray([d.rows],np.float32)
                    if synth.shape[1]!=len(tokens)+1:raise ValueError("Decoder feature alignment")
            del d,projected,encoded
            if args.lifecycle=="staged":sessions.close(DEC)
            if synth is None:continue
            u=sessions.open(UNIT);t=time.perf_counter()
            logits,durations=u.run(["logits","durations"],{"features":synth,"chars":chars,"char_lens":lengths})
            sessions.after_run(UNIT)
            finite(logits,durations);dur=durations[0]
            if duration_start>len(dur) or np.any(dur<0) or int(dur.sum())!=logits.shape[1]:
                raise ValueError("Invalid unit duration context")
            offset=int(dur[:duration_start].sum());ids=logits[0,offset:].argmax(-1)
            ids=(np.where((ids==1)|(ids==2),5,ids)-4).astype(np.int64)
            if getattr(args,"capture_prefix_fixture",False) and finished:
                raw_logits=logits[0,offset:]
                top1_ids=raw_logits.argmax(-1)
                top1_values=np.take_along_axis(raw_logits,top1_ids[:,None],axis=-1).reshape(-1)
                remaining=raw_logits.copy()
                remaining[np.arange(len(top1_ids)),top1_ids]=-np.inf
                top2_ids=remaining.argmax(-1)
                top2_values=np.take_along_axis(raw_logits,top2_ids[:,None],axis=-1).reshape(-1)
                prefix_fixture={"features":synth.copy(),"chars":chars.copy(),"char_lens":lengths.copy(),
                                "durations":dur.copy(),"duration_offset":np.asarray(offset,dtype=np.int64),\n                                "unit_ids":ids.copy(),"top1_ids":top1_ids.copy(),
                                "top1_values":top1_values.copy(),"top2_ids":top2_ids.copy(),
                                "top2_values":top2_values.copy()}
            if capture_unit:
                unit_fixture={"features":synth,"chars":chars,"char_lens":lengths,"durations":dur,"unit_ids":ids}
            stage["units"]+=time.perf_counter()-t;del u,logits,synth
            if args.lifecycle=="staged":sessions.close(UNIT)
            if len(ids)<(1 if finished else 50):continue
            if np.any(ids<0) or np.any(ids>=10000):raise ValueError("Invalid acoustic unit")
            unit_ids.extend(int(x) for x in ids)
            v=sessions.open(VOC);t=time.perf_counter()
            audio=v.run(["waveform"],{"units":ids[None,:]})[0].reshape(-1)
            sessions.after_run(VOC)
            finite(audio)
            if not len(audio):raise ValueError("Empty vocoder output")
            stage["vocoder"]+=time.perf_counter()-t;del v
            if args.lifecycle=="staged":sessions.close(VOC)
            unit_count+=len(ids);vocoder_unit_ids.extend(int(x) for x in ids)
            waves.append(audio);sample_count+=len(audio)
            if first is None:first={"processing_seconds":time.perf_counter()-begin,"source_seconds":consumed/RATE,"before_eof":not finished}
            duration_start=len(dur) if finished else max(0,len(dur)-1)
        end=time.perf_counter()
        if timeline_enabled:finish_update(end)
        compute=end-begin
    finally:
        if resident is None:
            t=time.perf_counter();sessions.close_all();close=time.perf_counter()-t
    audio=np.concatenate(waves) if waves else np.empty(0,np.float32)
    h=token_hash(tokens)
    coreml_node_events_by_model={name:count_provider_nodes(sessions.profiles,name,"CoreMLExecutionProvider")
                                 for name in sessions.coreml_target_models}
    coreml_node_time_ms_by_model={name:sum(int(value[1]) for key,value in sessions.profiles.get(name,{}).items()
                                  if key.split("/",1)[0]=="CoreMLExecutionProvider")/1000.0
                                  for name in sessions.coreml_target_models}
    coreml_nodes=sum(coreml_node_events_by_model.values())
    coreml_placement_valid=None if not sessions.coreml_target_models else bool(sessions.coreml_target_models) and all(
        coreml_node_events_by_model[name]>0 for name in sessions.coreml_target_models)
    success=bool(final_eos and len(audio)>0 and np.sqrt(np.mean(audio**2))>1e-5)
    result={"status":"PASS" if success else "FAIL","scope":"offline WAV benchmark; prefix replay is not real microphone streaming",
        "architecture":platform.machine(),"platform":platform.platform(),"ort":ort.__version__,"available_providers":ort.get_available_providers(),
        "requested_provider":args.provider,"coreml_compute_units":args.compute_units,"registered_providers":sessions.placement,
        "provider_options":sessions.provider_options,"coreml_target_models":list(sessions.coreml_target_models),
        "coreml_node_events_by_model":coreml_node_events_by_model,
        "coreml_node_time_ms_by_model":coreml_node_time_ms_by_model,"coreml_node_events":coreml_nodes,
        "coreml_session_errors":sessions.coreml_errors,"coreml_placement_valid":coreml_placement_valid,
        "require_coreml_placement":args.require_coreml_placement,
        "mlx_decoder_node_events":count_provider_nodes(sessions.profiles,DEC,"MLXExecutionProvider"),
        "mlx_target_models":list(sessions.mlx_target_models),
        "mlx_node_events_by_model":{name:count_provider_nodes(sessions.profiles,name,"MLXExecutionProvider") for name in sessions.mlx_target_models},
        "provider_note":"Node events establish ORT EP assignment only; they do not independently establish physical GPU/ANE execution or total unified-memory use.",
        "lifecycle":args.lifecycle,"threads":args.threads,"quiet":args.quiet,"thread_pool_mode":sessions.thread_pool_mode,
        "trace":bool(sessions.trace_models),"trace_models":sorted(sessions.trace_models),
        "trace_first_calls":args.trace_first_calls,
        "model_manifest_sha256":model_hash,"experimental_model_patches":decoder_patch,
        "pcm_sha256":pcm_hash,"input_seconds":duration,"output_seconds":len(audio)/RATE,
        "target_tokens":len(tokens)-prefix_count,"token_sha256":h,"token_ids":tokens,"final_eos":final_eos,
        "reference_token_match":h==REFERENCE_TOKENS if pcm_hash==REFERENCE_PCM and args.schedule==0 else None,
        "acoustic_units":unit_count,"committed_acoustic_units":len(unit_ids),
        "unit_sha256":hashlib.sha256(np.asarray(unit_ids,dtype="<i8").tobytes()).hexdigest(),
        "waveform_samples":len(audio),"waveform_sha256":hashlib.sha256(np.asarray(audio,dtype="<f4").tobytes()).hexdigest(),"waveform_rms":float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.,
        "schedule_frames":args.schedule,"first_audio":first,"verify_seconds":verify_seconds,"initial_load_seconds":initial_load,
        "initial_load_by_model":{} if reused else dict(sessions.load_log),"resident_sessions_reused":reused,"processing_seconds":compute,"processing_rtf":compute/duration,"final_close_seconds":close,
        "peak_process_rss_mib":rss_peak(),"stage_seconds":stage,"encoder_calls":encoder_calls,"decoder_calls":decoder_calls,
        "decoder_decisions":decisions,"ort_provider_events":sessions.profiles}
    if timeline_enabled:result["prefix_timeline"]=prefix_timeline(updates,duration)
    if capture_unit:
        if unit_fixture is None:raise RuntimeError("No UnitY2 fixture captured")
        np.savez(out/"unit-fixture.npz",**unit_fixture)
    if getattr(args,"capture_prefix_fixture",False):
        if prefix_fixture is None:raise RuntimeError("No final prefix UnitY2 fixture captured")
        np.savez(out/"prefix-fixture.npz",**prefix_fixture)
    if len(audio):
        np.save(out/"waveform.npy",audio)
        with wave.open(str(out/"translation.wav"),"wb") as f:
            f.setnchannels(1);f.setsampwidth(2);f.setframerate(RATE)
            f.writeframes((np.clip(audio,-1,1)*32767).astype("<i2").tobytes())
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    emit(json.dumps(result,indent=2))
    return 0 if success else 1

def resident_aba(args):
    """Three complete utterances in one process; only model sessions persist."""
    if args.lifecycle!="persistent" or args.schedule!=0 or args.trace or args.capture_unit_fixture:
        raise ValueError("Resident A/B/A requires persistent EOF-only untraced sessions")
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    pcm,_=read_wav(args.wav)
    if len(pcm)<3*RATE:raise ValueError("Resident A/B/A needs a recording of at least 3 seconds")
    short=out/"short-input.wav"
    with wave.open(str(short),"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE)
        w.writeframes(pcm[len(pcm)//3:].astype("<i2").tobytes())
    resident={};reports=[];close=0.
    try:
        for i,wav in enumerate((args.wav,str(short),args.wav),1):
            a=argparse.Namespace(**vars(args));a.wav=wav;a.output=str(out/str(i))
            emit(f"Resident utterance {i}/3")
            if run(a,resident)!=0:raise RuntimeError(f"Resident utterance {i} failed")
            reports.append(json.loads((Path(a.output)/"report.json").read_text()))
    finally:
        if "sessions" in resident:
            t=time.perf_counter();resident["sessions"].close_all();close=time.perf_counter()-t
    result=resident_summary(reports,close)
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    emit(json.dumps(result,indent=2))
    return 0 if result["status"]=="PASS" else 1

def resident_summary(reports,close):
    a,b,c=reports
    keys=("model_manifest_sha256","pcm_sha256","token_sha256","unit_sha256","waveform_samples","waveform_sha256")
    repeat=all(a[k]==c[k] for k in keys)
    novel=a["pcm_sha256"]!=b["pcm_sha256"] and a["input_seconds"]!=b["input_seconds"]
    reused=[r["resident_sessions_reused"] for r in reports]==[False,True,True]
    good=repeat and novel and reused and all(r["status"]=="PASS" and r["final_eos"] for r in reports)
    return {"status":"PASS" if good else "FAIL","scope":"Resident offline A/B/A speech; not live streaming",
            "repeat_exact":repeat,"novel_input_length":novel,"session_reuse_verified":reused,
            "cold_rtf":a["processing_rtf"],"novel_length_rtf":b["processing_rtf"],"repeat_rtf":c["processing_rtf"],
            "aggregate_processing_rtf":sum(r["processing_seconds"] for r in reports)/sum(r["input_seconds"] for r in reports),
            "peak_process_rss_mib":max(r["peak_process_rss_mib"] for r in reports),
            "final_close_seconds":close,"utterances":reports}

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model");p.add_argument("--wav");p.add_argument("--output")
    p.add_argument("--schedule",type=int,choices=(0,64,256),default=0)
    p.add_argument("--provider",choices=("cpu","coreml-encoder","coreml-decoder","coreml-synthesis","mlx-decoder","mlx-text","mlx-floating"),default="cpu")
    p.add_argument("--compute-units",choices=("ALL","CPUAndGPU","CPUAndNeuralEngine"),default="ALL")
    p.add_argument("--lifecycle",choices=("persistent","staged"),default="persistent")
    p.add_argument("--threads",type=int,choices=range(1,9),default=4)
    p.add_argument("--trace",action="store_true");p.add_argument("--trace-models",type=parse_trace_models,default=())
    p.add_argument("--trace-first-calls",type=int,default=0)
    p.add_argument("--allow-decoder-pow-fold",action="store_true",
                   help="Accept the verified CI-only exact FP16 p_choose scalar constant-fold patch")
    p.add_argument("--quiet",action="store_true");p.add_argument("--require-coreml-placement",action="store_true")
    p.add_argument("--capture-unit-fixture",action="store_true",help="CI-only EOF unit boundary capture")
    p.add_argument("--prefix-timeline",action="store_true",help="Record offline prefix update timings and paced-arrival estimate")
    p.add_argument("--capture-prefix-fixture",action="store_true",help="Capture final prefix UnitY2 features and top-two logits for parity diagnosis")
    p.add_argument("--resident-aba",action="store_true",help="Run original WAV, shorter segment, original WAV in resident sessions")
    p.add_argument("--mlx-self-test",action="store_true")
    p.add_argument("--self-test",action="store_true")
    return p

def main():
    p=parser();a=p.parse_args()
    if a.mlx_self_test:
        if not a.output:p.error("--mlx-self-test requires --output")
        from mlx_screen import preflight
        preflight(Path(a.output))
        return 0
    if a.self_test:
        assert platform.machine() in ("arm64","aarch64","x86_64","AMD64")
        assert filterbank(np.zeros(213440,np.int16)).shape==(1332,80)
        assert list(schedule(213440,0))==[(213440,1332,True)]
        assert "CPUExecutionProvider" in ort.get_available_providers()
        emit(json.dumps({"architecture":platform.machine(),"ort":ort.__version__,"providers":ort.get_available_providers()}))
        return 0
    if not all((a.model,a.wav,a.output)):p.error("--model, --wav and --output are required")
    return resident_aba(a) if a.resident_aba else run(a)

if __name__=="__main__":
    sys.exit(main())
