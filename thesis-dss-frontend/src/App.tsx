import { Routes, Route, Navigate, useNavigate } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import AppLayout from "@/components/layout/AppLayout";
import LoginPage from "@/pages/LoginPage";
import UploadPage from "@/pages/UploadPage";
import ClusteringPage from "@/pages/ClusteringPage";
import FahpPage from "@/pages/FahpPage";
import VikorPage from "@/pages/VikorPage";
import SensitivityPage from "@/pages/SensitivityPage";
import ExportPage from "@/pages/ExportPage";
import HistoryPage from "@/pages/HistoryPage";
import CompanySettingsPage from "@/pages/CompanySettingsPage";
import type { AuthUser } from "@/pages/LoginPage";
import { getToken, setToken } from "@/lib/auth";

const queryClient = new QueryClient();

function RequireAuth({ children }: { children: React.ReactNode }) {
  if (!getToken()) return <Navigate to="/login" replace />;
  return <>{children}</>;
}

export default function App() {
  const navigate = useNavigate();

  const handleAuth = ({ token, user }: { token: string; user: AuthUser }) => {
    setToken(token);
    localStorage.setItem("user", JSON.stringify(user));
    navigate("/upload", { replace: true });
  };

  return (
    <QueryClientProvider client={queryClient}>
      <Routes>
        <Route
          path="/login"
          element={getToken() ? <Navigate to="/upload" replace /> : <LoginPage onLogin={handleAuth} />}
        />
        <Route path="/" element={<Navigate to={getToken() ? "/upload" : "/login"} replace />} />
        <Route
          element={
            <RequireAuth>
              <AppLayout />
            </RequireAuth>
          }
        >
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/clustering" element={<ClusteringPage />} />
          <Route path="/fahp" element={<FahpPage />} />
          <Route path="/vikor" element={<VikorPage />} />
          <Route path="/sensitivity" element={<SensitivityPage />} />
          <Route path="/export" element={<ExportPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/settings" element={<CompanySettingsPage />} />
        </Route>
        <Route path="*" element={<Navigate to={getToken() ? "/upload" : "/login"} replace />} />
      </Routes>
    </QueryClientProvider>
  );
}