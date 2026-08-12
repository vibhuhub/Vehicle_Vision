import {
  useEffect,
  useMemo,
  useState,
} from "react";

import {
  Maximize2,
  Minus,
  Plus,
  Redo2,
  RotateCcw,
  Save,
  Trash2,
  Undo2,
} from "lucide-react";

import {
  API_BASE_URL,
  errorMessage,
} from "../../api/client";

import {
  deleteROI,
  getROI,
  reloadProcessingROI,
  saveROI,
  type ROIConfig,
  type ROIPoint,
} from "../../api/roiApi";

import {
  Button,
  Card,
  ErrorPanel,
} from "../UI";

import {
  clampPoint,
  validatePolygon,
} from "./roiGeometry";

import {
  ROICanvas,
} from "./ROICanvas";

import {
  useROIHistory,
} from "./useROIHistory";

export function ROIEditor() {
  const history =
    useROIHistory();

  const [
    livePoints,
    setLivePoints,
  ] = useState<
    ROIPoint[] | null
  >(null);

  const [
    drawing,
    setDrawing,
  ] = useState(false);

  const [
    selectedIndex,
    setSelectedIndex,
  ] = useState<number | null>(
    null,
  );

  const [
    sourceWidth,
    setSourceWidth,
  ] = useState(1920);

  const [
    sourceHeight,
    setSourceHeight,
  ] = useState(1080);

  const [
    loading,
    setLoading,
  ] = useState(true);

  const [
    saving,
    setSaving,
  ] = useState(false);

  const [
    error,
    setError,
  ] = useState("");

  const [
    message,
    setMessage,
  ] = useState("");

  const [
    refreshToken,
    setRefreshToken,
  ] = useState(
    Date.now(),
  );

  const [
    zoom,
    setZoom,
  ] = useState(1);

  const points =
    livePoints
    ?? history.points;

  const validationError =
    validatePolygon(points);

  const imageUrl =
    useMemo(
      () =>
        `${API_BASE_URL}/api/video/raw/snapshot?v=${refreshToken}`,
      [
        refreshToken,
      ],
    );

  useEffect(
    () => {
      void (
        async () => {
          setLoading(true);
          setError("");

          try {
            const config =
              await getROI();

            if (config) {
              setSourceWidth(
                config.source_width,
              );

              setSourceHeight(
                config.source_height,
              );

              const zone =
                config.zones.find(
                  (item) =>
                    item.id ===
                    config.active_zone_id,
                )
                ?? config.zones[0];

              history.replace(
                zone?.points
                ?? [],
              );
            }
          } catch {
            history.replace([]);
          } finally {
            setLoading(false);
          }
        }
      )();
    },
    [],
  );

  function addPoint(
    point: ROIPoint,
  ) {
    const next = [
      ...history.points,
      clampPoint(
        point,
        sourceWidth,
        sourceHeight,
      ),
    ];

    history.commit(next);
    setSelectedIndex(
      next.length - 1,
    );
  }

  function movePoint(
    index: number,
    point: ROIPoint,
  ) {
    const next =
      points.map(
        (
          existing,
          candidate,
        ) =>
          candidate === index
            ? clampPoint(
                point,
                sourceWidth,
                sourceHeight,
              )
            : existing,
      );

    setLivePoints(next);
  }

  function finishMove(
    index: number,
    point: ROIPoint,
  ) {
    const base =
      livePoints
      ?? history.points;

    const next =
      base.map(
        (
          existing,
          candidate,
        ) =>
          candidate === index
            ? clampPoint(
                point,
                sourceWidth,
                sourceHeight,
              )
            : existing,
      );

    setLivePoints(null);
    history.commit(next);
  }

  function deletePoint(
    index: number,
  ) {
    history.commit(
      points.filter(
        (
          _,
          candidate,
        ) =>
          candidate !== index,
      ),
    );

    setLivePoints(null);
    setSelectedIndex(null);
  }

  async function clearROI() {
    setError("");
    setMessage("");

    try {
      await deleteROI();
    } catch {
      // Clearing locally is still useful if no ROI exists yet.
    }

    history.replace([]);
    setLivePoints(null);
    setDrawing(false);
    setSelectedIndex(null);
    setMessage(
      "ROI cleared.",
    );
  }

  async function save() {
    const validation =
      validatePolygon(points);

    if (validation) {
      setError(validation);
      return;
    }

    setSaving(true);
    setError("");
    setMessage("");

    try {
      const config:
        ROIConfig = {
          version: 2,
          configured: true,
          source_width:
            sourceWidth,
          source_height:
            sourceHeight,
          use_roi_mask: true,
          draw_roi: true,
          draw_roi_overlay: false,
          active_zone_id:
            "gate-roi",
          zones: [
            {
              id:
                "gate-roi",
              name:
                "Gate ROI",
              kind:
                "DETECTION_ZONE",
              enabled:
                true,
              color:
                "#22c55e",
              opacity:
                0.18,
              line_width:
                3,
              points,
            },
          ],
        };

      const saved =
        await saveROI(config);

      const zone =
        saved.zones.find(
          (item) =>
            item.id ===
            saved.active_zone_id,
        )
        ?? saved.zones[0];

      history.replace(
        zone?.points
        ?? points,
      );

      await reloadProcessingROI();

      setDrawing(false);
      setMessage(
        "ROI saved and recognition reloaded.",
      );
    } catch (reason) {
      setError(
        errorMessage(reason),
      );
    } finally {
      setSaving(false);
    }
  }

  async function fullscreen() {
    const element =
      document.querySelector(
        ".roi-editor-shell",
      );

    if (
      element instanceof
      HTMLElement
    ) {
      await element.requestFullscreen();
    }
  }

  if (loading) {
    return (
      <Card>
        Loading ROI editor...
      </Card>
    );
  }

  return (
    <div className="roi-editor-shell">
      {
        error &&
        (
          <ErrorPanel
            message={error}
          />
        )
      }

      {
        message &&
        (
          <div className="roi-success">
            {message}
          </div>
        )
      }

      <Card>
        <div className="roi-toolbar">
          <Button
            onClick={
              () =>
                setDrawing(
                  (value) =>
                    !value,
                )
            }
          >
            {
              drawing
                ? "Finish polygon"
                : "Draw polygon"
            }
          </Button>

          <Button
            variant="secondary"
            disabled={
              !history.canUndo
            }
            onClick={
              history.undo
            }
          >
            <Undo2 size={16} />
            Undo
          </Button>

          <Button
            variant="secondary"
            disabled={
              !history.canRedo
            }
            onClick={
              history.redo
            }
          >
            <Redo2 size={16} />
            Redo
          </Button>

          <Button
            variant="secondary"
            onClick={
              () =>
                setRefreshToken(
                  Date.now(),
                )
            }
          >
            <RotateCcw size={16} />
            Refresh frame
          </Button>

          <Button
            variant="secondary"
            onClick={
              () =>
                setZoom(
                  (value) =>
                    Math.max(
                      0.5,
                      value - 0.1,
                    ),
                )
            }
          >
            <Minus size={16} />
          </Button>

          <span className="roi-zoom">
            {
              Math.round(
                zoom * 100,
              )
            }%
          </span>

          <Button
            variant="secondary"
            onClick={
              () =>
                setZoom(
                  (value) =>
                    Math.min(
                      2.5,
                      value + 0.1,
                    ),
                )
            }
          >
            <Plus size={16} />
          </Button>

          <Button
            variant="secondary"
            onClick={
              () =>
                void fullscreen()
            }
          >
            <Maximize2 size={16} />
            Fullscreen
          </Button>

          <Button
            variant="danger"
            onClick={
              () =>
                void clearROI()
            }
          >
            <Trash2 size={16} />
            Clear
          </Button>

          <Button
            disabled={
              saving ||
              Boolean(
                validationError,
              )
            }
            onClick={
              () =>
                void save()
            }
          >
            <Save size={16} />
            {
              saving
                ? "Saving..."
                : "Save & reload"
            }
          </Button>
        </div>

        <div className="roi-help">
          <span>
            Left-click:
            add point
          </span>

          <span>
            Drag:
            move point
          </span>

          <span>
            Right-click:
            delete point
          </span>

          <span>
            Minimum:
            3 points
          </span>
        </div>

        <ROICanvas
          width={sourceWidth}
          height={sourceHeight}
          points={points}
          color="#22c55e"
          opacity={0.18}
          lineWidth={3}
          drawing={drawing}
          selectedIndex={
            selectedIndex
          }
          imageUrl={imageUrl}
          zoom={zoom}
          onCanvasPoint={
            addPoint
          }
          onPointMove={
            movePoint
          }
          onPointMoveEnd={
            finishMove
          }
          onPointDelete={
            deletePoint
          }
          onSelectPoint={
            setSelectedIndex
          }
        />

        <div className="roi-footer">
          <span>
            Resolution:
            {" "}
            {sourceWidth}
            ×
            {sourceHeight}
          </span>

          <span>
            Points:
            {" "}
            {points.length}
          </span>

          <span>
            Mode:
            {" "}
            {
              drawing
                ? "Drawing"
                : "Editing"
            }
          </span>

          <span
            className={
              validationError
                ? "roi-invalid"
                : "roi-valid"
            }
          >
            {
              validationError
                ?? "Polygon is valid"
            }
          </span>
        </div>
      </Card>
    </div>
  );
}
