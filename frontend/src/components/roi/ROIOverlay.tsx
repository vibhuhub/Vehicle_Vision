import type { ROIPoint as Point } from "../../api/roiApi";
import { ROIPoint } from "./ROIPoint";

interface Props {
  width:number; height:number; points:Point[]; selectedPoint:number|null;
  color:string; opacity:number; lineWidth:number; drawing:boolean;
  onCanvasClick:(event:React.MouseEvent<SVGSVGElement>)=>void;
  onPointDown:(index:number,event:React.PointerEvent<SVGCircleElement>)=>void;
  onPointDelete:(index:number,event:React.MouseEvent<SVGCircleElement>)=>void;
}
export function ROIOverlay(props:Props) {
  const polygon=props.points.map(p=>`${p.x},${p.y}`).join(" ");
  return <svg className={props.drawing?"roi-overlay drawing":"roi-overlay"}
    viewBox={`0 0 ${props.width} ${props.height}`} preserveAspectRatio="none"
    onClick={props.onCanvasClick}>
    {props.points.length>=2&&<polyline points={polygon}
      fill={props.points.length>=3?props.color:"none"}
      fillOpacity={props.points.length>=3?props.opacity:0}
      stroke={props.color} strokeWidth={props.lineWidth}
      vectorEffect="non-scaling-stroke" className="roi-polygon"/>}
    {props.points.map((p,i)=><ROIPoint key={`${i}-${p.x}-${p.y}`}
      x={p.x} y={p.y} index={i} selected={props.selectedPoint===i}
      onPointerDown={e=>props.onPointDown(i,e)}
      onContextMenu={e=>props.onPointDelete(i,e)}/>)}
  </svg>;
}
