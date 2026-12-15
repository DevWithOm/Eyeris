import React, { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { checkHealth } from "../../services/api";

export function BrandLogo({ to = "/" }) {
  return (
    <Link
      to={to}
      className="flex items-center gap-gutter-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary rounded-full pr-2"
    >
      <span
        className="w-10 h-10 rounded-full bg-light-primary-container flex items-center justify-center text-light-primary"
        aria-hidden="true"
      >
        <svg
          width="22"
          height="22"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6z" />
          <circle cx="12" cy="12" r="3" />
        </svg>
      </span>
      <span className="font-headline text-headline-sm text-light-on-surface tracking-tight">EYERIS</span>
    </Link>
  );
}

export default function Navbar() {
  const location = useLocation();
  const [backendStatus, setBackendStatus] = useState({ checked: false, connected: false });

  useEffect(() => {
    let isMounted = true;
    async function verifyBackend() {
      try {
        const res = await checkHealth();
        if (isMounted) {
          setBackendStatus({ checked: true, connected: res.status === "ok" || res.status === "degraded" });
        }
      } catch {
        if (isMounted) {
          setBackendStatus({ checked: true, connected: false });
        }
      }
    }
    verifyBackend();
    const interval = setInterval(verifyBackend, 15000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  const isDashboard = location.pathname === "/dashboard";
  const isNewScreening = location.pathname === "/screening/new";
  const isHistory = location.pathname === "/history";

  const navLinks = [
    { to: "/dashboard", label: "Dashboard", mobileLabel: "Dashboard", active: isDashboard },
    { to: "/screening/new", label: "New Screening", mobileLabel: "New Screening", active: isNewScreening },
    { to: "/history", label: "Screening History", mobileLabel: "History", active: isHistory },
  ];

  return (
    <header className="sticky top-0 z-30 bg-pure-white border-b border-light-outline-variant no-print">
      <div className="max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin h-20 flex items-center justify-between gap-gutter-md">
        <BrandLogo to="/" />

        <nav
          aria-label="Primary navigation"
          className="hidden md:flex items-center gap-gutter-xs bg-light-surface-container-low p-1.5 rounded-full border border-light-outline-variant"
        >
          {navLinks.map((link) => (
            <Link
              key={link.to}
              to={link.to}
              aria-current={link.active ? "page" : undefined}
              className={
                link.active
                  ? "rounded-full bg-pure-white text-light-primary px-5 py-2 font-body text-label-lg shadow-sm transition-colors duration-state-change ease-state-change"
                  : "rounded-full text-light-on-surface-variant hover:text-light-on-surface hover:bg-pure-white px-5 py-2 font-body text-label-lg transition-colors duration-state-change ease-state-change"
              }
            >
              <span>{link.label}</span>
            </Link>
          ))}
        </nav>

        <div className="flex items-center gap-gutter-sm">
          <span
            role="status"
            title={backendStatus.connected ? "FastAPI backend reachable" : "Backend unreachable at :8000"}
            className="inline-flex items-center gap-2 rounded-full bg-light-primary-container text-light-on-primary-container px-4 py-1.5 font-body text-label-md"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                !backendStatus.checked
                  ? "bg-light-outline"
                  : backendStatus.connected
                    ? "bg-light-grade-0"
                    : "bg-light-error"
              }`}
              aria-hidden="true"
            />
            <span>
              {!backendStatus.checked
                ? "Checking API..."
                : backendStatus.connected
                  ? "API Connected"
                  : "API Offline"}
            </span>
          </span>
        </div>
      </div>

      <nav
        aria-label="Mobile navigation"
        className="md:hidden border-t border-light-outline-variant px-gutter-md py-2 flex items-center justify-around gap-gutter-xs bg-pure-white"
      >
        {navLinks.map((link) => (
          <Link
            key={link.to}
            to={link.to}
            aria-current={link.active ? "page" : undefined}
            className={
              link.active
                ? "rounded-full bg-light-primary-container text-light-on-primary-container px-4 py-1.5 font-body text-label-md"
                : "rounded-full text-light-on-surface-variant px-4 py-1.5 font-body text-label-md"
            }
          >
            {link.mobileLabel}
          </Link>
        ))}
      </nav>
    </header>
  );
}
