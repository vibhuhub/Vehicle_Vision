from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any
@dataclass(frozen=True)
class RecognizerResult:
    engine:str; text:str; raw_text:str; confidence:float; success:bool; processing_time_ms:float; error:str|None=None
    def to_dict(self)->dict[str,Any]:
        d=asdict(self); d['confidence']=round(self.confidence,4); d['processing_time_ms']=round(self.processing_time_ms,2); return d
@dataclass(frozen=True)
class EnsembleOCRResult:
    easyocr:RecognizerResult; parseq:RecognizerResult; final_text:str; selected_engine:str; agreement_score:float; combined_confidence:float; exact_agreement:bool; valid:bool; validation_reason:str|None; processing_time_ms:float
    @property
    def success(self)->bool:return bool(self.final_text and self.valid)
    def to_dict(self)->dict[str,Any]: return {'easyocr':self.easyocr.to_dict(),'parseq':self.parseq.to_dict(),'final_text':self.final_text,'selected_engine':self.selected_engine,'agreement_score':round(self.agreement_score,4),'combined_confidence':round(self.combined_confidence,4),'exact_agreement':self.exact_agreement,'valid':self.valid,'validation_reason':self.validation_reason,'processing_time_ms':round(self.processing_time_ms,2),'success':self.success}
