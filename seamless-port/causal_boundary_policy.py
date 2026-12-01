"""Causal candidate, not proof of semantic source consumption.
Thresholds declared before the third speaker set is evaluated. Raw 16k PCM;
600ms of 20ms windows each <=250 RMS (not aggregate RMS). No future samples.
"""
import numpy as np

def quiet_tail(pcm,available,start):
    n=9600
    if available<start or available>len(pcm) or available-start<n:return False
    x=np.asarray(pcm[available-n:available],dtype=np.float32).reshape(-1,320)
    return bool(np.all(np.mean(x*x,axis=1)<=250**2))

def can_reset(finished,frames,target_tokens,has_audio,eos,probability,quiet):
    return bool(not finished and frames>=384 and target_tokens>=3 and has_audio
                and eos and probability>=.5 and quiet)
