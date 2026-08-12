import {
  PageHeader,
} from "../components/UI";

import {
  ROIEditor,
} from "../components/roi/ROIEditor";

import "../styles/roi.css";

export function ROIPage() {
  return (
    <>
      <PageHeader
        title="ROI Editor"
        subtitle="Draw and manage the active gate detection region"
      />

      <ROIEditor />
    </>
  );
}
