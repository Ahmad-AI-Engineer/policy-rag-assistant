const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("inputForm");
const inputEl = document.getElementById("input");
const sendBtn = document.getElementById("sendBtn");
const downloadBtn = document.getElementById("downloadBtn");

const sessionId = globalThis.crypto?.randomUUID?.() || `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;
const conversation = [];
let isStreaming = false;

function addMessage(role) {
  const wrap = document.createElement("div");
  wrap.className = `msg msg--${role}`;
  const bubble = document.createElement("div");
  bubble.className = "msg__bubble";
  wrap.appendChild(bubble);
  messagesEl.appendChild(wrap);
  scrollToBottom();
  return bubble;
}

function showTyping(bubble) {
  bubble.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setInputEnabled(enabled) {
  inputEl.disabled = !enabled;
  sendBtn.disabled = !enabled;
}

function autoGrow() {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + "px";
}

async function sendMessage(text) {
  if (isStreaming) return;
  isStreaming = true;
  setInputEnabled(false);

  addMessage("user").textContent = text;
  conversation.push({ role: "user", content: text });

  const botBubble = addMessage("bot");
  showTyping(botBubble);

  let answer = "";
  let gotFirstToken = false;

  try {
    const res = await fetch("/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });

    if (!res.ok || !res.body) throw new Error(`Server responded ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIndex;
      while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
        const rawEvent = buffer.slice(0, sepIndex);
        buffer = buffer.slice(sepIndex + 2);
        const dataLine = rawEvent.split("\n").find((line) => line.startsWith("data:"));
        if (!dataLine) continue;

        const payload = dataLine.slice(5).trim();
        if (payload === "[DONE]") {
          if (!gotFirstToken) {
            renderError(botBubble, "The assistant did not return a response.");
            return;
          }
          finishStream(botBubble, answer);
          return;
        }

        let obj;
        try {
          obj = JSON.parse(payload);
        } catch {
          continue;
        }

        if (obj.error) {
          renderError(botBubble, obj.error);
          return;
        }

        if (typeof obj.token === "string") {
          if (!gotFirstToken) {
            gotFirstToken = true;
            botBubble.textContent = "";
          }
          answer += obj.token;
          botBubble.textContent = answer;
          scrollToBottom();
        }
      }
    }

    if (!gotFirstToken) {
      renderError(botBubble, "The connection closed before a response arrived.");
      return;
    }
    finishStream(botBubble, answer);
  } catch (err) {
    console.error("Chat stream failed:", err);
    renderError(botBubble, "Could not reach the assistant. Please try again.");
  } finally {
    if (isStreaming) endStreaming();
  }
}

function finishStream(bubble, answer) {
  const finalText = answer.trim();
  if (!finalText) {
    renderError(bubble, "The assistant returned an empty response.");
    return;
  }
  bubble.textContent = finalText;
  conversation.push({ role: "assistant", content: finalText });
  downloadBtn.disabled = false;
  endStreaming();
}

function renderError(bubble, message) {
  bubble.parentElement.classList.remove("msg--bot");
  bubble.parentElement.classList.add("msg--error");
  bubble.textContent = `Connection problem: ${message}`;
  endStreaming();
}

function endStreaming() {
  isStreaming = false;
  setInputEnabled(true);
  inputEl.focus();
}

inputEl.addEventListener("input", autoGrow);

inputEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    formEl.requestSubmit();
  }
});

formEl.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = inputEl.value.trim();
  if (!text || isStreaming) return;
  inputEl.value = "";
  autoGrow();
  sendMessage(text);
});

function downloadConversation() {
  if (!conversation.length) return;
  const lines = ["Policy Assistant - Conversation", ""];
  for (const turn of conversation) {
    lines.push(`${turn.role === "user" ? "You" : "Assistant"}: ${turn.content}`, "");
  }
  const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "policy-conversation.txt";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

downloadBtn.addEventListener("click", downloadConversation);
inputEl.focus();
