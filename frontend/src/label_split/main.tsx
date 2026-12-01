import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { LabelSplitPage } from "./LabelSplitPage";
import "../annotate/page.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <LabelSplitPage />
  </StrictMode>,
);
