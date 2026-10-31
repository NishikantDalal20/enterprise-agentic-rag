// Enterprise Agentic RAG — Frontend JavaScript Client

// --- State Management ---
let sessionId = localStorage.getItem("rag_session_id");
if (!sessionId) {
  sessionId = "thread_" + Math.random().toString(36).substring(2, 10) + "_" + Date.now().toString(36);
  localStorage.setItem("rag_session_id", sessionId);
}

const API_BASE = window.location.origin;

// DOM Elements
const messagesContainer = document.getElementById("messagesContainer");
const chatForm = document.getElementById("chatForm");
const userInput = document.getElementById("userInput");
const sessionIdDisplay = document.getElementById("sessionIdDisplay");
const copySessionBtn = document.getElementById("copySessionBtn");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const runIngestBtn = document.getElementById("runIngestBtn");
const ingestPath = document.getElementById("ingestPath");
const wipeCollection = document.getElementById("wipeCollection");
const ingestSpinner = document.getElementById("ingestSpinner");
const ingestMsg = document.getElementById("ingestMsg");
const clearChatBtn = document.getElementById("clearChatBtn");
const viewGraphBtn = document.getElementById("viewGraphBtn");
const graphModal = document.getElementById("graphModal");
const closeModalBtn = document.getElementById("closeModalBtn");
const modalOverlay = document.getElementById("modalOverlay");
const mermaidCode = document.getElementById("mermaidCode");

// Display Session ID
sessionIdDisplay.textContent = sessionId.substring(0, 14) + "...";

// Copy Session ID
copySessionBtn.addEventListener("click", () => {
  navigator.clipboard.writeText(sessionId).then(() => {
    copySessionBtn.textContent = "✅";
    setTimeout(() => { copySessionBtn.textContent = "📋"; }, 1500);
  });
});

// Auto-resize input textarea
userInput.addEventListener("input", function() {
  this.style.height = "auto";
  this.style.height = Math.min(this.scrollHeight, 140) + "px";
});

// Handle Enter to submit (Shift+Enter for newline)
userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.dispatchEvent(new Event("submit"));
  }
});

// Clickable suggestion chips
document.querySelectorAll(".chip").forEach(chip => {
  chip.addEventListener("click", () => {
    const query = chip.getAttribute("data-query");
    userInput.value = query;
    chatForm.dispatchEvent(new Event("submit"));
  });
});

// Check Backend Health
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      const data = await res.json();
      statusDot.className = "status-dot online";
      statusText.textContent = `Online • ${data.llm_model || 'Groq'}`;
    } else {
      statusDot.className = "status-dot offline";
      statusText.textContent = "Backend Degraded";
    }
  } catch (err) {
    statusDot.className = "status-dot offline";
    statusText.textContent = "Backend Offline";
  }
}
checkHealth();
setInterval(checkHealth, 15000);

// Document Ingestion
runIngestBtn.addEventListener("click", async () => {
  const path = ingestPath.value.trim() || "DATA/true_data";
  const wipe = wipeCollection.checked;

  ingestSpinner.classList.remove("hidden");
  runIngestBtn.disabled = true;
  ingestMsg.classList.add("hidden");

  try {
    const res = await fetch(`${API_BASE}/ingest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: path, wipe: wipe })
    });
    const data = await res.json();
    if (res.ok) {
      const summary = data.summary || {};
      ingestMsg.className = "ingest-msg success";
      ingestMsg.textContent = `Indexed ${summary.chunks_indexed || 0} chunks from ${summary.files_processed || 0} files!`;
    } else {
      ingestMsg.className = "ingest-msg error";
      ingestMsg.textContent = data.detail || "Ingestion failed.";
    }
  } catch (err) {
    ingestMsg.className = "ingest-msg error";
    ingestMsg.textContent = `Error: ${err.message}`;
  } finally {
    ingestSpinner.classList.add("hidden");
    runIngestBtn.disabled = false;
    ingestMsg.classList.remove("hidden");
  }
});

// Clear Chat & Reset Memory
clearChatBtn.addEventListener("click", () => {
  sessionId = "thread_" + Math.random().toString(36).substring(2, 10) + "_" + Date.now().toString(36);
  localStorage.setItem("rag_session_id", sessionId);
  sessionIdDisplay.textContent = sessionId.substring(0, 14) + "...";
  
  // Clear messages except welcome card
  const welcomeCard = document.getElementById("welcomeCard");
  messagesContainer.innerHTML = "";
  if (welcomeCard) {
    messagesContainer.appendChild(welcomeCard);
  }
});

// View Mermaid Graph Modal
viewGraphBtn.addEventListener("click", async () => {
  graphModal.classList.remove("hidden");
  mermaidCode.textContent = "Fetching LangGraph workflow schema...";
  try {
    const res = await fetch(`${API_BASE}/graph`);
    const text = await res.text();
    mermaidCode.textContent = text || "No graph schema returned.";
  } catch (err) {
    mermaidCode.textContent = `Error fetching graph: ${err.message}`;
  }
});

function closeModal() {
  graphModal.classList.add("hidden");
}
closeModalBtn.addEventListener("click", closeModal);
modalOverlay.addEventListener("click", closeModal);

// Helper: Escape HTML
function escapeHtml(text) {
  const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
  return String(text).replace(/[&<>"']/g, m => map[m]);
}

// Helper: Simple Markdown formatting (bold, code, lists)
function formatMarkdown(text) {
  if (!text) return "";
  let formatted = escapeHtml(text);
  // Code blocks
  formatted = formatted.replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>');
  // Inline code
  formatted = formatted.replace(/`([^`]+)`/g, '<code>$1</code>');
  // Bold
  formatted = formatted.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  // Newlines
  formatted = formatted.replace(/\n/g, '<br>');
  return formatted;
}

// Append Message to UI
function appendMessage(role, content, thoughtProcess = [], sources = []) {
  const msgEl = document.createElement("div");
  msgEl.className = `message ${role}`;

  const avatar = role === "user" ? "👤" : "🤖";
  
  let extraHtml = "";

  // Thought process accordion
  if (thoughtProcess && thoughtProcess.length > 0) {
    const stepsHtml = thoughtProcess.map(s => `<div>⚙️ ${escapeHtml(s)}</div>`).join("");
    extraHtml += `
      <div class="thought-process">
        <div class="thought-header" onclick="this.nextElementSibling.classList.toggle('hidden')">
          <span>🧠 Agent Reasoning (${thoughtProcess.length} steps)</span>
          <span>▼</span>
        </div>
        <div class="thought-steps hidden">
          ${stepsHtml}
        </div>
      </div>
    `;
  }

  // Citations & Sources expander
  if (sources && sources.length > 0) {
    const citationsHtml = sources.map((s, idx) => {
      const srcName = typeof s === 'object' ? (s.source || 'Document') : 'Document';
      const snippet = typeof s === 'object' ? (s.content || '') : String(s);
      return `
        <div class="citation-card">
          <div class="citation-title">[${idx + 1}] ${escapeHtml(srcName)}</div>
          <div class="citation-snippet">${escapeHtml(snippet.substring(0, 300))}${snippet.length > 300 ? '...' : ''}</div>
        </div>
      `;
    }).join("");

    extraHtml += `
      <div class="citations-box">
        <div class="citations-header" onclick="this.nextElementSibling.classList.toggle('hidden')">
          <span>📄 Retrieved Citations (${sources.length} sources)</span>
          <span>▼</span>
        </div>
        <div class="citations-list hidden">
          ${citationsHtml}
        </div>
      </div>
    `;
  }

  msgEl.innerHTML = `
    <div class="message-avatar">${avatar}</div>
    <div class="message-body">
      ${extraHtml}
      <div class="message-content">${formatMarkdown(content)}</div>
    </div>
  `;

  messagesContainer.appendChild(msgEl);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// Append Typing Indicator
function showTypingIndicator() {
  const el = document.createElement("div");
  el.className = "message assistant typing-msg";
  el.id = "typingIndicator";
  el.innerHTML = `
    <div class="message-avatar">🤖</div>
    <div class="message-body">
      <div class="typing-indicator">
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
        <span class="typing-dot"></span>
      </div>
    </div>
  `;
  messagesContainer.appendChild(el);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function removeTypingIndicator() {
  const el = document.getElementById("typingIndicator");
  if (el) el.remove();
}

// Chat Form Submit
chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = userInput.value.trim();
  if (!text) return;

  // Clear input
  userInput.value = "";
  userInput.style.height = "auto";

  // Hide welcome card if present
  const welcomeCard = document.getElementById("welcomeCard");
  if (welcomeCard) welcomeCard.style.display = "none";

  // 1. Render User message
  appendMessage("user", text);

  // 2. Show thinking indicator
  showTypingIndicator();

  // 3. Send query to FastAPI backend
  try {
    const res = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        q: text,
        thread_id: sessionId
      })
    });

    const data = await res.json();
    removeTypingIndicator();

    if (res.ok) {
      appendMessage("assistant", data.answer, data.thought_process, data.sources);
    } else {
      appendMessage("assistant", `Error: ${data.detail || 'Failed to process request.'}`);
    }
  } catch (err) {
    removeTypingIndicator();
    appendMessage("assistant", `Connection Error: Could not reach backend server at ${API_BASE}. (${err.message})`);
  }
});

