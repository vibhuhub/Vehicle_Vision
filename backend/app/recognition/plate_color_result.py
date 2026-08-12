from __future__ import annotations
from dataclasses import asdict,dataclass
from typing import Any,Literal
PlateColor=Literal['GREEN','WHITE','YELLOW','BLACK','RED','BLUE','UNKNOWN']; PowerType=Literal['EV','LIKELY_EV','NON_EV','UNKNOWN']
@dataclass(frozen=True)
class PlateColorResult:
    plate_color:PlateColor; color_confidence:float; green_ratio:float; yellow_ratio:float; white_ratio:float; black_ratio:float; dominant_hue:float|None; dominant_saturation:float|None; dominant_value:float|None; power_type:PowerType; ev_confidence:float; success:bool; rejection_reason:str|None
    def to_dict(self)->dict[str,Any]:
        d=asdict(self); return {k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()}
