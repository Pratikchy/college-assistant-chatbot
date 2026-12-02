const chatMessages = document.getElementById('chat-messages');
const messageInput = document.getElementById('message-input');
const sendBtn = document.getElementById('send-btn');

// Auto-scroll to bottom
function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Escape HTML entities before applying safe inline formatting
function escapeHtml(text) {
    return text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatBotText(text) {
    const escaped = escapeHtml(text);
    return escaped.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
}

// Add message to chat
function addMessage(content, isUser = false, className = '') {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'} ${className}`.trim();

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    if (isUser) {
        contentDiv.textContent = content;
    } else {
        contentDiv.innerHTML = formatBotText(String(content ?? ''));
    }

    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

// Show typing indicator
function showTyping() {
    addMessage('CollegeBot is typing...', false, 'typing');
}

// Clear typing
function clearTyping() {
    const typingMsg = chatMessages.querySelector('.typing');
    if (typingMsg) typingMsg.remove();
}

// Send message
async function sendMessage() {
    const message = messageInput.value.trim();
    if (!message || sendBtn.disabled) return;

    addMessage(message, true);
    messageInput.value = '';
    sendBtn.disabled = true;
    showTyping();

    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ message }),
        });

        const data = await response.json();
        clearTyping();

        if (!response.ok || !data || typeof data.response !== 'string') {
            addMessage(data?.error || 'Sorry, something went wrong. Please try again.', false);
        } else {
            addMessage(data.response, false);
        }
    } catch (error) {
        clearTyping();
        addMessage('Sorry, unable to reach the server. Please try again.', false);
    } finally {
        sendBtn.disabled = false;
        messageInput.focus();
    }
}

// Event listeners
sendBtn.addEventListener('click', sendMessage);

messageInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        sendMessage();
    }
});

// Welcome message
addMessage('Hello! Welcome to PAST College Chatbot. How can I help? Type "help" for topics.');

// Focus input
messageInput.focus();
