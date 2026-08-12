interface Props {
  x: number; y: number; index: number; selected: boolean;
  onPointerDown: (event: React.PointerEvent<SVGCircleElement>) => void;
  onContextMenu: (event: React.MouseEvent<SVGCircleElement>) => void;
}
export function ROIPoint({x,y,index,selected,onPointerDown,onContextMenu}: Props) {
  return <g>
    <circle cx={x} cy={y} r={selected?8:6}
      className={selected?"roi-point selected":"roi-point"}
      onPointerDown={onPointerDown} onContextMenu={onContextMenu}/>
    <text x={x+10} y={y-10} className="roi-point-label">{index+1}</text>
  </g>;
}
