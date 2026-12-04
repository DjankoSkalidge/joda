import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { SortBoxesPage } from "./SortBoxesPage";
import "../annotate/page.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <SortBoxesPage />
  </StrictMode>,
);
