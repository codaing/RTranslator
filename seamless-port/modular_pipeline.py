"""Host-only SenseVoice -> M2M100/CT2 -> M5-TTS ONNX feasibility screen."""
import argparse,gc,hashlib,json,os,re,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from sacrebleu.metrics import CHRF,BLEU
from num2words import num2words

def digest(data):return hashlib.sha256(data).hexdigest()
def file_digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
def rss_current_mib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):return int(line.split()[1])/1024
    except (OSError,ValueError,IndexError):
        pass
    return None
def as_text(result,postprocess):
    if isinstance(result,(list,tuple)):
        if not result:raise ValueError("empty ASR result")
        result=result[0]
    raw=(result.get("text") or result.get("sentence") or result.get("transcript") or "") if isinstance(result,dict) else str(result)
    value=postprocess(raw).strip()
    if not value:raise ValueError("ASR returned empty text")
    return value
def resample16(x,sr):
    if sr==16000:return np.ascontiguousarray(x,dtype=np.float32)
    g=np.gcd(sr,16000)
    return np.ascontiguousarray(resample_poly(x,16000//g,sr//g),dtype=np.float32)
def transcribe(asr,postprocess,path,lang):
    t=time.perf_counter();r=asr([str(path)],language=lang,use_itn=True)
    return as_text(r,postprocess),time.perf_counter()-t
def score(rows,key):
    chrf=CHRF();bleu=BLEU(effective_order=True)
    return {"chrf":chrf.corpus_score([r[key] for r in rows],[[r["reference"] for r in rows]]).score,
            "bleu":bleu.corpus_score([r[key] for r in rows],[[r["reference"] for r in rows]]).score}
def translate(translator,tokenizer,text,glossary=None):
    translation_input=text
    glossary_applied=[]
    for source_term,target_term in sorted((glossary or {}).items(),key=lambda item:len(item[0]),reverse=True):
        if source_term in translation_input:
            translation_input=translation_input.replace(source_term,target_term)
            glossary_applied.append(source_term)
    tokenizer.src_lang="zh"
    source=tokenizer.convert_ids_to_tokens(tokenizer.encode(translation_input))
    prefix=[tokenizer.lang_code_to_token["en"]]
    result=translator.translate_batch([source],target_prefix=[prefix],beam_size=1,max_decoding_length=96,
                                      repetition_penalty=1.1,no_repeat_ngram_size=3,return_scores=True)
    ids=result[0].hypotheses[0][1:]
    value=tokenizer.decode(tokenizer.convert_tokens_to_ids(ids),skip_special_tokens=True).strip()
    if not value:raise ValueError("empty M2M100 translation")
    score=float(result[0].scores[0])
    return value,score,score/max(1,len(ids)),translation_input,glossary_applied
def english_normalize(text,*,lang="English",accent=None,cache_dir=None):
    # ARM64 PyPI has no Pynini 2.1.7 wheel; use explicit number verbalization
    # for this screen instead of silently importing the unavailable WFST TN.
    if str(lang).strip().lower() not in ("en","english"):return text
    def verbalize(match):
        raw=match.group(0).replace(",","")
        if "." in raw:
            whole,fraction=raw.split(".",1)
            return num2words(int(whole))+" point "+" ".join(num2words(int(d)) for d in fraction)
        return num2words(int(raw))
    return re.sub(r"(?<![A-Za-z0-9])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9])",verbalize,text)

def run(fixtures,baseline_artifact,out,m5_repo,glossary_json=None):
    fixtures,baseline_artifact,out,m5_repo=map(Path,(fixtures,baseline_artifact,out,m5_repo))
    glossary=json.loads(Path(glossary_json).read_text()) if glossary_json else {}
    out.mkdir(parents=True,exist_ok=True)
    memory_stages={}
    manifest=json.loads((fixtures/"manifest.json").read_text())
    if len(manifest.get("cases",[]))!=6:raise ValueError("expected six paired fixtures")
    screens=[p for p in baseline_artifact.rglob("screen.json") if p.parent.name=="baseline-a"]
    if len(screens)!=1:raise FileNotFoundError("baseline-a/screen.json missing or duplicated")
    baseline=json.loads(screens[0].read_text());base_dir=screens[0].parent
    if baseline.get("mode")!="baseline":raise ValueError("wrong baseline mode")
    base_by_case={r["case"]:r["report"] for r in baseline["rows"]}
    if set(base_by_case)!={c["case"] for c in manifest["cases"]}:raise ValueError("baseline fixture mismatch")
    base_waves={}
    for c in manifest["cases"]:
        label=c["case"];p=base_dir/label/"waveform.npy"
        if not p.is_file():raise FileNotFoundError("missing baseline audio "+label)
        raw=(fixtures/(label+".pcm")).read_bytes()
        if digest(raw)!=c["pcm_sha256"]:raise ValueError("fixture digest mismatch "+label)
        base_waves[label]=np.load(p,allow_pickle=False).reshape(-1)
        if not base_by_case[label].get("pass") or not base_by_case[label].get("final_eos"):
            raise ValueError("baseline did not complete "+label)
    baseline_source=sum(r["input_seconds"] for r in base_by_case.values())
    baseline_processing=sum(r["processing_seconds"] for r in base_by_case.values())
    baseline_rtf=baseline_processing/baseline_source

    from modelscope.hub.snapshot_download import snapshot_download
    from funasr_onnx import SenseVoiceSmall
    from funasr_onnx.utils.postprocess_utils import rich_transcription_postprocess
    t=time.perf_counter();sense_dir=snapshot_download("iic/SenseVoiceSmall")
    asr_download_s=time.perf_counter()-t
    sense_quant=Path(sense_dir)/"model_quant.onnx"
    asr_export_s=0.0
    if not sense_quant.is_file():
        export_code="""import sys
from funasr_onnx import SenseVoiceSmall
SenseVoiceSmall(sys.argv[1],batch_size=1,quantize=True)
"""
        t=time.perf_counter()
        subprocess.run([sys.executable,"-c",export_code,str(sense_dir)],check=True)
        asr_export_s=time.perf_counter()-t
    t=time.perf_counter();asr=SenseVoiceSmall(sense_dir,batch_size=1,quantize=True)
    asr_init_s=time.perf_counter()-t
    memory_stages["after_sensevoice_load"]=rss_current_mib()
    print(json.dumps({"sensevoice_download_s":asr_download_s,
      "sensevoice_export_subprocess_s":asr_export_s,"sensevoice_onnx_load_s":asr_init_s,
      "torch_loaded_in_benchmark_process":"torch" in sys.modules}),flush=True)

    # Transcribe all baseline samples first and choose the clearest English
    # reference prompt rather than assuming the first fixture is best.
    baseline_asr_rows=[];baseline_asr_times={};baseline_text_by_case={}
    for c in manifest["cases"]:
        label=c["case"];base16=resample16(base_waves[label],24000)
        base_path=out/(label+"-baseline-asr.wav")
        sf.write(base_path,base16,16000,subtype="PCM_16")
        spoken,elapsed=transcribe(asr,rich_transcription_postprocess,base_path,"en")
        baseline_text_by_case[label]=spoken;baseline_asr_times[label]=elapsed
        baseline_asr_rows.append({"case":label,"reference":c["reference"],"text":spoken})
    prompt_case=max(baseline_asr_rows,key=lambda r:CHRF().sentence_score(r["text"],[r["reference"]]).score)["case"]
    prompt_wav=out/"baseline-voice-prompt.wav"
    sf.write(prompt_wav,base_waves[prompt_case],24000,subtype="PCM_16")
    prompt_text=english_normalize(baseline_text_by_case[prompt_case],lang="English")
    prompt_asr_s=baseline_asr_times[prompt_case]
    if not any(ch.isascii() and ch.isalpha() for ch in prompt_text):raise ValueError("voice prompt ASR is not English")
    memory_stages["after_baseline_asr"]=rss_current_mib()

    from transformers import AutoTokenizer
    import ctranslate2
    ct2_dir=Path.home()/".cache"/"ctranslate2"/"m2m100-418-int8"
    ct2_dir.parent.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    if not (ct2_dir/"model.bin").is_file():
        subprocess.run(["ct2-transformers-converter","--model","facebook/m2m100_418M",
                        "--output_dir",str(ct2_dir),"--quantization","int8"],check=True)
    convert_s=time.perf_counter()-t
    tokenizer=AutoTokenizer.from_pretrained("facebook/m2m100_418M")
    t=time.perf_counter()
    translator=ctranslate2.Translator(str(ct2_dir),device="cpu",compute_type="int8",
                                      inter_threads=1,intra_threads=4)
    mt_load_s=time.perf_counter()-t
    memory_stages["after_m2m100_load"]=rss_current_mib()

    sys.path.insert(0,str(m5_repo))
    from infer_onnx import M5Onnx
    import text_normalization
    text_normalization.normalize_text=english_normalize
    t=time.perf_counter()
    tts=M5Onnx("ASLP-lab/M5-TTS-50M-ONNX",threads=2,codec_mode="cached",
               revision="6a00949",verify=True,device="cpu")
    tts_load_s=time.perf_counter()-t
    # The voice prompt is fixed across this six-case screen. Encode it once,
    # then release the codec encoder session before generating candidate speech.
    from infer_onnx import read_reference
    prompt_audio=read_reference(str(prompt_wav),tts.sample_rate)
    prompt_codes=tts.encode_reference(prompt_audio)
    tts.sessions.pop("codec_encoder")
    tts.encode_reference=lambda _audio:prompt_codes
    gc.collect()
    memory_stages["after_m5_tts_load_and_prompt_cache"]=rss_current_mib()

    rows=[]
    for c in manifest["cases"]:
        label=c["case"]
        raw=np.fromfile(fixtures/(label+".pcm"),dtype="<i2")
        if not len(raw):raise ValueError("empty PCM")
        source_wav=out/(label+"-source.wav")
        sf.write(source_wav,raw.astype(np.float32)/32768.,16000,subtype="PCM_16")
        source_text,asr_s=transcribe(asr,rich_transcription_postprocess,source_wav,"zh")
        t=time.perf_counter();translated,mt_score,mt_score_per_token,translation_input,glossary_applied=translate(translator,tokenizer,source_text,glossary);mt_s=time.perf_counter()-t
        t=time.perf_counter()
        chunks=list(tts.generate(translated,str(prompt_wav),prompt_text,lang="English",
                                 seed=1234,max_frames=500,stream=True,chunk_frames=32))
        tts_s=time.perf_counter()-t;stats=dict(tts.stats)
        audio=np.concatenate(chunks) if chunks else np.empty(0,np.float32)
        if not len(audio) or not np.isfinite(audio).all():raise ValueError("invalid M5 audio "+label)
        audio_path=out/(label+"-m5.wav")
        sf.write(audio_path,audio,tts.sample_rate,subtype="PCM_16")
        output16=resample16(audio,tts.sample_rate)
        output16_path=out/(label+"-m5-asr.wav")
        sf.write(output16_path,output16,16000,subtype="PCM_16")
        spoken,output_asr_s=transcribe(asr,rich_transcription_postprocess,output16_path,"en")
        baseline_spoken=baseline_text_by_case[label]
        base_asr_s=baseline_asr_times[label]
        rows.append({"case":label,"source":c["source"],"reference":c["reference"],
          "source_asr":source_text,"translation_input":translation_input,"glossary_applied":glossary_applied,
          "translation":translated,"mt_score":mt_score,
          "mt_score_per_token":mt_score_per_token,"spoken_asr":spoken,
          "baseline_spoken_asr":baseline_spoken,"input_seconds":c["input_seconds"],
          "asr_seconds":asr_s,"mt_seconds":mt_s,"tts_seconds":tts_s,
          "pipeline_seconds":asr_s+mt_s+tts_s,
          "first_audio_seconds":asr_s+mt_s+float(stats.get("first_pcm_s") or 0),
          "tts_stats":stats,"output_seconds":len(audio)/tts.sample_rate,
          "audio_sha256":file_digest(audio_path),"output_asr_seconds":output_asr_s,
          "baseline_asr_seconds":base_asr_s,
          "baseline_processing_seconds":base_by_case[label]["processing_seconds"],
          "baseline_input_seconds":base_by_case[label]["input_seconds"]})
        tts._reset_codec()
        del chunks,audio,output16,raw,source_text,translated,spoken,baseline_spoken
        gc.collect()
        memory_stages["after_"+label]=rss_current_mib()
        (out/"report.partial.json").write_text(json.dumps({"rows":rows},ensure_ascii=False,indent=2)+"\n")
        print(json.dumps({"case":label,"asr_s":asr_s,"mt_s":mt_s,"tts_s":tts_s,
          "first_audio_s":rows[-1]["first_audio_seconds"],"tts_rtf":stats.get("rtf"),
          "mt_score":mt_score,"mt_score_per_token":mt_score_per_token,
          "eos":stats.get("eos")},ensure_ascii=False),flush=True)

    base_metrics=score(baseline_asr_rows,"text")
    mt_metrics=score(rows,"translation");audio_metrics=score(rows,"spoken_asr")
    source_chrf=CHRF().corpus_score([r["source_asr"] for r in rows],[[r["source"] for r in rows]]).score
    per_case=[]
    for r in rows:
        b=next(x for x in baseline_asr_rows if x["case"]==r["case"])
        per_case.append({"case":r["case"],
          "mt_chrf":CHRF().sentence_score(r["translation"],[r["reference"]]).score,
          "spoken_chrf":CHRF().sentence_score(r["spoken_asr"],[r["reference"]]).score,
          "baseline_audio_chrf":CHRF().sentence_score(b["text"],[b["reference"]]).score})
    source_total=sum(r["input_seconds"] for r in rows)
    pipeline_total=sum(r["pipeline_seconds"] for r in rows)
    baseline_total=sum(r["baseline_processing_seconds"] for r in rows)
    baseline_input=sum(r["baseline_input_seconds"] for r in rows)
    memory_stages["after_pipeline"]=rss_current_mib()
    result={"scope":"ARM64 host offline/chunked alternative; no Pixel or simultaneous-translation claim",
      "translation_decode":{"beam_size":1,"max_decoding_length":96,
        "repetition_penalty":1.1,"no_repeat_ngram_size":3},
      "translation_glossary":{"enabled":bool(glossary),"entries":glossary},
      "models":{"sensevoice":"ModelScope iic/SenseVoiceSmall resolved snapshot",
        "m2m100":"facebook/m2m100_418M -> CTranslate2 INT8",
        "m5_tts":"ASLP-lab/M5-TTS-50M-ONNX@6a00949",
        "m5_code":"ASLP-lab/M5-TTS@7b82cece14214243c444ae857260b60f41c169b7"},
      "model_load_seconds":{"sensevoice_download":asr_download_s,"sensevoice_export_subprocess":asr_export_s,
        "sensevoice_onnx_load":asr_init_s,
        "m2m100_conversion":convert_s,
        "m2m100_runtime":mt_load_s,"m5_tts":tts_load_s,"prompt_asr":prompt_asr_s},
      "baseline":{"processing_seconds":baseline_total,"source_seconds":baseline_input,
        "rtf":baseline_total/baseline_input,"spoken_asr":base_metrics},
      "candidate":{"processing_seconds":pipeline_total,"source_seconds":source_total,
        "rtf":pipeline_total/source_total,"source_asr_chrf":source_chrf,
        "translation":mt_metrics,"spoken_audio_asr":audio_metrics,
        "tts_eos":sum(bool(r["tts_stats"].get("eos")) for r in rows),
        "count":len(rows),"peak_rss_mib":rss(),"current_rss_stages_mib":memory_stages},
      "candidate_vs_baseline_rtf":(pipeline_total/source_total)/(baseline_total/baseline_input),
      "case_quality":per_case,"prompt_text":prompt_text,"prompt_case":prompt_case,
      "tts_normalization":"simple English number verbalization with num2words; Pynini/WeTextProcessing not installed on ARM64 host","rows":rows}
    quality=bool(mt_metrics["chrf"]>=base_metrics["chrf"]-2 and mt_metrics["bleu"]>=base_metrics["bleu"]-2
      and audio_metrics["chrf"]>=base_metrics["chrf"]-2 and audio_metrics["bleu"]>=base_metrics["bleu"]-2
      and all(x["spoken_chrf"]>=x["baseline_audio_chrf"]-10 for x in per_case))
    result["quality_screen"]=quality
    result["speed_screen"]=bool(result["candidate"]["rtf"]<.8 and result["candidate"]["rtf"]<=result["baseline"]["rtf"]*.75)
    result["memory_screen"]=bool(result["candidate"]["peak_rss_mib"]<=4608)
    result["screen_pass"]=bool(quality and result["speed_screen"] and result["memory_screen"]
      and result["candidate"]["tts_eos"]==6)
    (out/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","case_quality")},ensure_ascii=False),flush=True)
    if not result["screen_pass"]:raise RuntimeError("modular alternative failed quality/speed/memory gate")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("fixtures","baseline_artifact","out","m5_repo"):p.add_argument(k)
    p.add_argument("--glossary-json")
    run(**vars(p.parse_args()))
