const EMAIL_KEY = "legal-rag-user-email";

// The user's email is sent as user_id, so the server applies that user's folder access.
export function getUserEmail() {
  return localStorage.getItem(EMAIL_KEY) || "";
}

export function setUserEmail(email) {
  localStorage.setItem(EMAIL_KEY, email);
}

export function clearUserEmail() {
  localStorage.removeItem(EMAIL_KEY);
}

export function newSessionId() {
  return crypto.randomUUID();
}
