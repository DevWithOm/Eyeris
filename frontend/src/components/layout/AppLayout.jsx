import React from "react";
import Navbar from "./Navbar";

export function Footer() {
  return (
    <footer className="border-t border-light-outline-variant bg-pure-white mt-auto no-print">
      <div className="max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-lg flex flex-col sm:flex-row items-center justify-between gap-gutter-sm">
        <span className="font-body text-body-md text-light-on-surface-variant">
          EYERIS · AI-Assisted Diabetic Retinopathy Screening
        </span>
        <span className="font-body text-label-md text-light-on-surface-variant">
          Clinical decision support only · Requires clinician confirmation
        </span>
      </div>
    </footer>
  );
}

export default function AppLayout({ children }) {
  return (
    <div className="bg-light-surface text-light-on-surface font-body min-h-screen flex flex-col">
      <Navbar />
      <div className="flex-1 flex flex-col">{children}</div>
      <Footer />
    </div>
  );
}
