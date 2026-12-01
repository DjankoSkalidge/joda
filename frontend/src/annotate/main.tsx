import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { AnnotatePage } from "./AnnotatePage";
import "./page.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <AnnotatePage />
  </StrictMode>,
);
