import React from "react";
import { Route, Routes } from "react-router-dom";
import AppLayout from "./components/layout/AppLayout";
import Landing from "./pages/Landing";
import Dashboard from "./pages/Dashboard";
import NewScreening from "./pages/NewScreening";
import ScreeningHistory from "./pages/ScreeningHistory";
import ScreeningDetails from "./pages/ScreeningDetails";
import Reports from "./pages/Reports";
import NotFound from "./pages/NotFound";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route
        path="/dashboard"
        element={
          <AppLayout>
            <Dashboard />
          </AppLayout>
        }
      />
      <Route
        path="/screening/new"
        element={
          <AppLayout>
            <NewScreening />
          </AppLayout>
        }
      />
      <Route
        path="/history"
        element={
          <AppLayout>
            <ScreeningHistory />
          </AppLayout>
        }
      />
      <Route
        path="/screening/:caseId"
        element={
          <AppLayout>
            <ScreeningDetails />
          </AppLayout>
        }
      />
      <Route
        path="/reports/:caseId"
        element={
          <AppLayout>
            <Reports />
          </AppLayout>
        }
      />
      <Route
        path="*"
        element={
          <AppLayout>
            <NotFound />
          </AppLayout>
        }
      />
    </Routes>
  );
}
