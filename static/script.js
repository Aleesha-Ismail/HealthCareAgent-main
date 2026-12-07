const chatBox = document.getElementById("chat-box");
const input = document.getElementById("message");

input.addEventListener("keypress", function (e) {

    if (e.key === "Enter") {

        sendMessage();

    }

});


function addMessage(text, type) {

    const div = document.createElement("div");

    div.className = "message " + type;

    div.innerHTML = text;

    chatBox.appendChild(div);

    chatBox.scrollTop = chatBox.scrollHeight;

    return div;

}


async function sendMessage() {

    const message = input.value.trim();

    if (message === "") return;

    addMessage(message, "user");

    input.value = "";

    const thinking = addMessage("Thinking...", "bot");

    const response = await fetch("/chat", {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({
            message: message
        })

    });

    const data = await response.json();

    let html = `${data.answer}`;

    if (data.sources.length) {

        html += "<div class='sources'><br><b>Retrieved Documents</b><br>";

        data.sources.forEach(doc => {

            html += `
            <hr>

            <b>Disease:</b> ${doc.focus_area}<br>

            <b>Source:</b> ${doc.source}<br>

            <b>Similarity:</b> ${doc.score.toFixed(3)}

            `;

        });

        html += "</div>";

    }

    thinking.innerHTML = html;

    chatBox.scrollTop = chatBox.scrollHeight;

}