const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const message = document.getElementById("message");

async function startGesture() {
    message.textContent = "Starting NEXUS AI...";

    try {
        const response = await fetch("/start", {
            method: "POST"
        });

        const data = await response.json();
        message.textContent = data.message;

        checkStatus();

    } catch (error) {
        message.textContent = "Unable to connect to server.";
    }
}

async function stopGesture() {
    message.textContent = "Stopping NEXUS AI...";

    try {
        const response = await fetch("/stop", {
            method: "POST"
        });

        const data = await response.json();
        message.textContent = data.message;

        checkStatus();

    } catch (error) {
        message.textContent = "Unable to stop gesture control.";
    }
}

async function checkStatus() {
    try {
        const response = await fetch("/status");
        const data = await response.json();

        if (data.running) {
            message.textContent = "NEXUS AI is RUNNING";
        } else {
            message.textContent = "NEXUS AI is STOPPED";
        }
    } catch (error) {
        message.textContent = "Server connection unavailable.";
    }
}

checkStatus();