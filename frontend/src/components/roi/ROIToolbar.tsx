import { Check, Eraser, Redo2, RotateCcw, Save, Undo2 } from "lucide-react";
import { Button } from "../UI";

interface Props {
  drawing:boolean; canUndo:boolean; canRedo:boolean; pointCount:number; busy:boolean;
  onDraw:()=>void; onFinish:()=>void; onUndo:()=>void; onRedo:()=>void;
  onReset:()=>void; onClear:()=>void; onSave:()=>void;
}
export function ROIToolbar(p:Props) {
  return <div className="roi-toolbar">
    {!p.drawing?<Button onClick={p.onDraw}>Draw polygon</Button>:
      <Button onClick={p.onFinish} disabled={p.pointCount<3}><Check size={16}/>Finish</Button>}
    <Button variant="secondary" onClick={p.onUndo} disabled={!p.canUndo}><Undo2 size={16}/>Undo</Button>
    <Button variant="secondary" onClick={p.onRedo} disabled={!p.canRedo}><Redo2 size={16}/>Redo</Button>
    <Button variant="secondary" onClick={p.onReset}><RotateCcw size={16}/>Refresh image</Button>
    <Button variant="danger" onClick={p.onClear}><Eraser size={16}/>Clear</Button>
    <Button onClick={p.onSave} disabled={p.busy||p.pointCount<3}><Save size={16}/>{p.busy?"Saving...":"Save & reload"}</Button>
  </div>;
}
