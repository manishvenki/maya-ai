// Optional runtime backend API base URL.
// Leave empty ("") when served by FastAPI or Vercel's built-in /api/* proxy.
// Set to your external HTTPS FastAPI origin (e.g., "https://maya-ai-api.onrender.com")
// when deploying the frontend separately from the backend.
window.MAYA_API_BASE_URL = window.MAYA_API_BASE_URL || "";
