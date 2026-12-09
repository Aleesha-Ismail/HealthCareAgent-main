const chatBox = document.getElementById("chat-box");
const input = document.getElementById("message");

input.addEventListener("keypress", function (event) {
    if (event.key === "Enter") {
        sendMessage();
    }
});


function addMessage(text, type) {
    const div = document.createElement("div");
    div.className = "message " + type;
    div.textContent = text;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
    return div;
}


function addSources(container, sources) {
    if (!Array.isArray(sources) || sources.length === 0) {
        return;
    }

    const wrapper = document.createElement("div");
    wrapper.className = "sources";
    wrapper.appendChild(document.createElement("br"));

    const title = document.createElement("b");
    title.textContent = "Retrieved documents";
    wrapper.appendChild(title);

    sources.forEach(function (doc) {
        wrapper.appendChild(document.createElement("hr"));

        const fields = [
            ["Disease", doc.focus_area],
            ["Source", doc.source],
            ["Similarity", Number(doc.score).toFixed(3)],
        ];

        fields.forEach(function (pair) {
            const label = document.createElement("b");
            label.textContent = pair[0] + ": ";
            wrapper.appendChild(label);
            wrapper.appendChild(document.createTextNode(String(pair[1] ?? "")));
            wrapper.appendChild(document.createElement("br"));
        });
    });

    container.appendChild(wrapper);
}


async function sendMessage() {
    const message = input.value.trim();

    if (message === "") {
        return;
    }

    addMessage(message, "user");
    input.value = "";

    const thinking = addMessage("Thinking...", "bot");

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ message: message })
        });

        if (!response.ok) {
            const detail = await response.json().catch(function () {
                return {};
            });
            throw new Error(detail.detail || "Request failed (" + response.status + ")");
        }

        const data = await response.json();
        thinking.textContent = data.answer;
        addSources(thinking, data.sources);
    } catch (error) {
        thinking.textContent = "Sorry, something went wrong: " + error.message;
    }

    chatBox.scrollTop = chatBox.scrollHeight;
}
