import React from "react";
import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <main className="flex-1 w-full max-w-3xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl flex items-center justify-center">
      <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl text-center flex flex-col items-center gap-gutter-md shadow-sm w-full">
        <span className="font-mono text-display-lg text-light-primary">404</span>
        <h1 className="font-headline text-headline-md text-light-on-surface">Page Not Found</h1>
        <p className="font-body text-body-md text-light-on-surface-variant max-w-md">
          The requested screening view or route does not exist in the EYERIS application.
        </p>
        <div className="flex flex-wrap items-center gap-gutter-sm pt-gutter-xs">
          <Link
            to="/dashboard"
            className="inline-flex items-center justify-center rounded-full bg-light-primary text-light-on-primary px-6 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
          >
            Return to Dashboard
          </Link>
          <Link
            to="/"
            className="inline-flex items-center justify-center rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-6 py-3 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
          >
            Home
          </Link>
        </div>
      </div>
    </main>
  );
}
