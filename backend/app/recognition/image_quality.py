from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any
import cv2, numpy as np
@dataclass(frozen=True)
class ImageQualityResult:
    width:int; height:int; sharpness:float; blur_score:float; brightness:float; contrast:float; saturation:float; exposure_score:float; noise_score:float; overall_score:float; usable:bool; rejection_reason:str|None
    def to_dict(self)->dict[str,Any]:
        d=asdict(self)
        return {k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()}
class ImageQualityAnalyzer:
    def __init__(self,*,minimum_width:int=20,minimum_height:int=8,minimum_overall_score:float=.22,minimum_blur_score:float=.04)->None:
        self._minimum_width=max(1,int(minimum_width)); self._minimum_height=max(1,int(minimum_height)); self._minimum_overall_score=float(minimum_overall_score); self._minimum_blur_score=float(minimum_blur_score)
    def analyze(self,image:np.ndarray)->ImageQualityResult:
        if not isinstance(image,np.ndarray) or image.size==0: raise ValueError('image must be a non-empty NumPy array.')
        h,w=image.shape[:2]; gray=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        sat=0.0 if image.ndim==2 else float(np.mean(cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,1]))/255.0
        sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var()); blur=min(1.0,sharp/500.0); bright=float(np.mean(gray))/255.0; contrast=min(1.0,float(np.std(gray))/128.0); exposure=max(0.0,1.0-abs(bright-.5)/.5)
        residual=cv2.absdiff(gray,cv2.GaussianBlur(gray,(3,3),0)); noise=max(0.0,1.0-float(np.mean(residual))/255.0*5.0); size=min(1.0,min(w/self._minimum_width,h/self._minimum_height)/2.0)
        overall=max(0.0,min(1.0,.35*blur+.20*exposure+.15*contrast+.15*noise+.10*size+.05*sat)); reason=None
        if w<self._minimum_width or h<self._minimum_height: reason='Plate crop is too small.'
        elif blur<self._minimum_blur_score: reason='Plate crop is too blurred.'
        elif overall<self._minimum_overall_score: reason='Plate crop quality is too low.'
        return ImageQualityResult(w,h,sharp,blur,bright,contrast,sat,exposure,noise,overall,reason is None,reason)
image_quality_analyzer=ImageQualityAnalyzer()
