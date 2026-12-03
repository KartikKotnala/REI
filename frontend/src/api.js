/**
 * API URL helper for local development (Vite proxy) and Render Static Site production builds.
 * Set VITE_API_BASE_URL (e.g. https://rei-backend.onrender.com) in Render Static Site env vars.
 */
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

export function apiUrl(path) {
  if (!path) return API_BASE_URL;
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE_URL}${normalized}`;
}

