export const getToken = () => localStorage.getItem("token");
export const setToken = (t: string) => localStorage.setItem("token", t);
export const clearToken = () => localStorage.removeItem("token");
export const getUser = () => {
  const raw = localStorage.getItem("user");
  return raw ? JSON.parse(raw) : null;
};
export const getSessionId = () => localStorage.getItem("session_id");
export const setSessionId = (id: string) => localStorage.setItem("session_id", id);
export const clearSessionId = () => localStorage.removeItem("session_id");