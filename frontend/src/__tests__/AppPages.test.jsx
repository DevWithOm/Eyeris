import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, cleanup } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import Dashboard from "../pages/Dashboard";
import NewScreening from "../pages/NewScreening";
import ScreeningDetails from "../pages/ScreeningDetails";
import ScreeningHistory from "../pages/ScreeningHistory";
import Reports from "../pages/Reports";
import * as api from "../services/api";

vi.mock("../services/api", async () => {
  const actual = await vi.importActual("../services/api");
  return {
    ...actual,
    checkHealth: vi.fn(),
    listScreenings: vi.fn(),
    submitScreening: vi.fn(),
    getScreening: vi.fn(),
    getExplanation: vi.fn(),
    getReport: vi.fn(),
    updateScreeningReview: vi.fn(),
  };
});

describe("EYERIS Frontend Pages", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it("renders Dashboard with backend statistics and recent screenings", async () => {
    api.checkHealth.mockResolvedValue({ status: "ok" });
    api.listScreenings.mockResolvedValue([
      {
        case_id: "EYE-1001",
        created_at: "2026-12-16T00:00:00Z",
        status: "completed",
        overall_quality_score: 0.91,
        predicted_grade: 2,
        grade_name: "Moderate",
        referable: true,
      },
    ]);

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("EYE-1001")).toBeTruthy();
      expect(screen.getByText("Total screenings")).toBeTruthy();
    });
  });

  it("validates image format and submits screening on NewScreening", async () => {
    api.submitScreening.mockResolvedValue({ case_id: "EYE-2002" });
    const { container } = render(
      <MemoryRouter>
        <NewScreening />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole("button", { name: /Continue to Image Upload/i }));
    const input = container.querySelector('input[type="file"]');
    const badFile = new File(["bad"], "notes.txt", { type: "text/plain" });
    fireEvent.change(input, { target: { files: [badFile] } });
    expect(screen.getByText(/Invalid file format/i)).toBeTruthy();

    global.URL.createObjectURL = vi.fn(() => "blob:mock-url");
    const goodFile = new File(["img"], "fundus.png", { type: "image/png" });
    fireEvent.change(input, { target: { files: [goodFile] } });

    const submitBtn = screen.getByRole("button", { name: /Assess Image Quality/i });
    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(api.submitScreening).toHaveBeenCalledWith(goodFile);
    });
  });

  it("displays missing Grad-CAM and unavailable segmentation honestly in ScreeningDetails", async () => {
    api.getScreening.mockResolvedValue({
      case_id: "EYE-3003",
      created_at: "2026-12-16T00:00:00Z",
      status: "rejected_quality",
      image_url: "/storage/cases/EYE-3003/fundus_input.png",
      quality_gradable: false,
      overall_quality_score: null,
      predicted_grade: null,
      grade_name: null,
      calibrated_confidence: null,
      uncertainty_score: null,
      referable: false,
      urgency: "manual_review",
      rationale: "IQA_ENGINE_UNAVAILABLE",
      action_required: "Perform manual review.",
    });
    api.getExplanation.mockResolvedValue({
      case_id: "EYE-3003",
      gradcam_heatmap_url: null,
      overlay_image_url: null,
      segmentation_mask_url: null,
      is_calibrated: false,
    });

    render(
      <MemoryRouter initialEntries={["/screening/EYE-3003"]}>
        <Routes>
          <Route path="/screening/:caseId" element={<ScreeningDetails />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("UNAVAILABLE")).toBeTruthy();
      expect(screen.getByText(/Grad-CAM unavailable/i)).toBeTruthy();
      expect(screen.getByText(/Lesion Segmentation: UNAVAILABLE/i)).toBeTruthy();
    });
  });

  it("renders ScreeningHistory error and filtering states", async () => {
    api.listScreenings.mockRejectedValueOnce(new Error("Backend offline"));
    render(
      <MemoryRouter>
        <ScreeningHistory />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/Backend offline/i)).toBeTruthy();
    });
  });

  it("renders Reports with honest quality unavailable state", async () => {
    api.getReport.mockResolvedValue({
      report_id: "RPT-4004",
      case_id: "EYE-4004",
      generated_at: "2026-12-16T00:00:00Z",
      summary_markdown: "# Report EYE-4004",
      screening_result: {
        quality: { is_gradable: false, overall_quality_score: null },
        classification: null,
        clinical_decision: {
          referral_recommended: false,
          urgency: "manual_review",
          rationale: "IQA unavailable",
          action_required: "Manual check",
        },
      },
    });

    render(
      <MemoryRouter initialEntries={["/reports/EYE-4004"]}>
        <Routes>
          <Route path="/reports/:caseId" element={<Reports />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/MANUAL REVIEW \/ RECAPTURE REQUIRED/i)).toBeTruthy();
      expect(screen.getByText(/UNAVAILABLE \(N\/A\)/i)).toBeTruthy();
      expect(screen.getByRole("button", { name: /Download Markdown/i })).toBeTruthy();
    });
  });
});
