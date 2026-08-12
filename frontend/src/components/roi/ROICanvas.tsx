import {
  useRef,
} from "react";

import type {
  ROIPoint,
} from "../../api/roiApi";

interface Props {
  width: number;
  height: number;
  points: ROIPoint[];
  color: string;
  opacity: number;
  lineWidth: number;
  drawing: boolean;
  selectedIndex: number | null;
  imageUrl: string;
  zoom: number;
  onCanvasPoint: (point: ROIPoint) => void;
  onPointMove: (index: number, point: ROIPoint) => void;
  onPointMoveEnd: (index: number, point: ROIPoint) => void;
  onPointDelete: (index: number) => void;
  onSelectPoint: (index: number | null) => void;
}

export function ROICanvas({
  width,
  height,
  points,
  color,
  opacity,
  lineWidth,
  drawing,
  selectedIndex,
  imageUrl,
  zoom,
  onCanvasPoint,
  onPointMove,
  onPointMoveEnd,
  onPointDelete,
  onSelectPoint,
}: Props) {
  const wrapperRef =
    useRef<HTMLDivElement | null>(
      null,
    );

  const polygon =
    points
      .map(
        (point) =>
          `${point.x},${point.y}`,
      )
      .join(" ");

  function toSourcePoint(
    clientX: number,
    clientY: number,
  ): ROIPoint | null {
    const wrapper =
      wrapperRef.current;

    if (!wrapper) {
      return null;
    }

    const rect =
      wrapper.getBoundingClientRect();

    if (
      rect.width <= 0 ||
      rect.height <= 0
    ) {
      return null;
    }

    return {
      x:
        (
          clientX -
          rect.left
        ) /
        rect.width *
        width,

      y:
        (
          clientY -
          rect.top
        ) /
        rect.height *
        height,
    };
  }

  function handleCanvasClick(
    event:
      React.MouseEvent<
        SVGSVGElement
      >,
  ) {
    if (!drawing) {
      onSelectPoint(null);
      return;
    }

    const point =
      toSourcePoint(
        event.clientX,
        event.clientY,
      );

    if (point) {
      onCanvasPoint(point);
    }
  }

  function beginPointDrag(
    index: number,
    event:
      React.PointerEvent<
        SVGCircleElement
      >,
  ) {
    event.preventDefault();
    event.stopPropagation();

    onSelectPoint(index);

    const move =
      (
        moveEvent:
          PointerEvent,
      ) => {
        const point =
          toSourcePoint(
            moveEvent.clientX,
            moveEvent.clientY,
          );

        if (point) {
          onPointMove(
            index,
            point,
          );
        }
      };

    const end =
      (
        endEvent:
          PointerEvent,
      ) => {
        window.removeEventListener(
          "pointermove",
          move,
        );

        window.removeEventListener(
          "pointerup",
          end,
        );

        const point =
          toSourcePoint(
            endEvent.clientX,
            endEvent.clientY,
          );

        if (point) {
          onPointMoveEnd(
            index,
            point,
          );
        }
      };

    window.addEventListener(
      "pointermove",
      move,
    );

    window.addEventListener(
      "pointerup",
      end,
    );
  }

  return (
    <div className="roi-canvas-viewport">
      <div
        ref={wrapperRef}
        className="roi-canvas"
        style={{
          aspectRatio:
            `${width} / ${height}`,

          transform:
            `scale(${zoom})`,
        }}
      >
        <img
          src={imageUrl}
          alt="Current camera frame"
          draggable={false}
        />

        <svg
          viewBox={
            `0 0 ${width} ${height}`
          }
          preserveAspectRatio="none"
          onClick={
            handleCanvasClick
          }
        >
          {
            points.length >= 2 &&
            (
              <polyline
                points={polygon}
                fill={
                  points.length >= 3
                    ? color
                    : "none"
                }
                fillOpacity={
                  points.length >= 3
                    ? opacity
                    : 0
                }
                stroke={color}
                strokeWidth={
                  lineWidth
                }
                vectorEffect="non-scaling-stroke"
              />
            )
          }

          {
            points.map(
              (
                point,
                index,
              ) => (
                <g
                  key={
                    `${index}-${point.x}-${point.y}`
                  }
                >
                  <circle
                    cx={point.x}
                    cy={point.y}
                    r={
                      selectedIndex === index
                        ? 10
                        : 8
                    }
                    className={
                      selectedIndex === index
                        ? "roi-vertex selected"
                        : "roi-vertex"
                    }
                    onPointerDown={
                      (event) =>
                        beginPointDrag(
                          index,
                          event,
                        )
                    }
                    onContextMenu={
                      (event) => {
                        event.preventDefault();
                        event.stopPropagation();
                        onPointDelete(index);
                      }
                    }
                  />

                  <text
                    x={
                      point.x + 14
                    }
                    y={
                      point.y - 14
                    }
                    className="roi-vertex-label"
                  >
                    {
                      index + 1
                    }
                  </text>
                </g>
              ),
            )
          }
        </svg>
      </div>
    </div>
  );
}
