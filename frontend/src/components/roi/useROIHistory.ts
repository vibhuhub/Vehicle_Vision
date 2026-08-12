import {
  useCallback,
  useState,
} from "react";

import type {
  ROIPoint,
} from "../../api/roiApi";

import {
  clonePoints,
} from "./roiGeometry";

export function useROIHistory(
  initialPoints: ROIPoint[] = [],
) {
  const [
    history,
    setHistory,
  ] = useState<ROIPoint[][]>([
    clonePoints(initialPoints),
  ]);

  const [
    index,
    setIndex,
  ] = useState(0);

  const current =
    history[index]
    ?? [];

  const commit =
    useCallback(
      (
        points: ROIPoint[],
      ) => {
        setHistory(
          (existing) => {
            const next = [
              ...existing.slice(
                0,
                index + 1,
              ),
              clonePoints(points),
            ];

            return next;
          },
        );

        setIndex(
          (value) =>
            value + 1,
        );
      },
      [
        index,
      ],
    );

  const replace =
    useCallback(
      (
        points: ROIPoint[],
      ) => {
        setHistory([
          clonePoints(points),
        ]);

        setIndex(0);
      },
      [],
    );

  const undo =
    useCallback(
      () => {
        setIndex(
          (value) =>
            Math.max(
              0,
              value - 1,
            ),
        );
      },
      [],
    );

  const redo =
    useCallback(
      () => {
        setIndex(
          (value) =>
            Math.min(
              history.length - 1,
              value + 1,
            ),
        );
      },
      [
        history.length,
      ],
    );

  return {
    points:
      clonePoints(current),

    commit,
    replace,
    undo,
    redo,

    canUndo:
      index > 0,

    canRedo:
      index <
      history.length - 1,
  };
}
