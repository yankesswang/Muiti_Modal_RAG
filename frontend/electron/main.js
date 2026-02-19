/**
 * Electron Main Process (Updated for External Backend)
 *
 * This version connects to an external backend server
 * instead of starting its own Python process.
 */

const { app, BrowserWindow, ipcMain, dialog } = require('electron');
const path = require('path');
const axios = require('axios');

let mainWindow;

// Configuration - Backend URL
const BACKEND_URL = process.env.BACKEND_URL || 'http://localhost:8000';

/**
 * Create the main application window
 */
function createWindow() {
    mainWindow = new BrowserWindow({
        width: 1400,
        height: 900,
        minWidth: 1000,
        minHeight: 600,
        webPreferences: {
            nodeIntegration: false,
            contextIsolation: true,
            preload: path.join(__dirname, 'preload.js')
        },
        title: 'Multimodal RAG System'
    });

    // Load the index.html
    mainWindow.loadFile(path.join(__dirname, '../src/index.html'));

    // Open DevTools in development mode
    if (process.argv.includes('--dev')) {
        mainWindow.webContents.openDevTools();
    }

    mainWindow.on('closed', () => {
        mainWindow = null;
    });

    // Pass backend URL to renderer
    mainWindow.webContents.on('did-finish-load', () => {
        mainWindow.webContents.send('backend-url', BACKEND_URL);
    });
}

/**
 * Check if backend is available
 */
async function checkBackend() {
    try {
        const response = await axios.get(`${BACKEND_URL}/health`, {
            timeout: 5000
        });
        return response.status === 200;
    } catch (error) {
        return false;
    }
}

/**
 * Wait for backend to be ready
 */
async function waitForBackend(maxAttempts = 10) {
    console.log('Checking backend availability...');

    for (let i = 0; i < maxAttempts; i++) {
        const isAvailable = await checkBackend();

        if (isAvailable) {
            console.log('✓ Backend is available!');
            return true;
        }

        console.log(`Attempt ${i + 1}/${maxAttempts}: Backend not available yet...`);
        await new Promise(resolve => setTimeout(resolve, 2000));
    }

    return false;
}

// App lifecycle events
app.whenReady().then(async () => {
    console.log('='.repeat(60));
    console.log('Multimodal RAG Desktop Application');
    console.log('='.repeat(60));
    console.log(`Backend URL: ${BACKEND_URL}`);
    console.log('='.repeat(60));

    // Check if backend is running
    const backendAvailable = await waitForBackend(3);

    if (!backendAvailable) {
        const choice = dialog.showMessageBoxSync({
            type: 'warning',
            title: 'Backend Not Available',
            message: 'Cannot connect to the backend server.',
            detail: `Please ensure the backend server is running at:\n${BACKEND_URL}\n\nStart it with:\ncd backend && ./start_backend.sh\n\nOr:\npython backend/server.py`,
            buttons: ['Continue Anyway', 'Exit'],
            defaultId: 1,
            cancelId: 1
        });

        if (choice === 1) {
            app.quit();
            return;
        }
    }

    // Create window
    createWindow();

    app.on('activate', () => {
        if (BrowserWindow.getAllWindows().length === 0) {
            createWindow();
        }
    });
});

app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
        app.quit();
    }
});

// IPC Handlers
ipcMain.handle('select-file', async () => {
    const result = await dialog.showOpenDialog(mainWindow, {
        properties: ['openFile'],
        filters: [
            { name: 'Images', extensions: ['jpg', 'jpeg', 'png', 'gif', 'bmp'] },
            { name: 'PDFs', extensions: ['pdf'] },
            { name: 'All Files', extensions: ['*'] }
        ]
    });

    return result.filePaths;
});

ipcMain.handle('select-files', async () => {
    const result = await dialog.showOpenDialog(mainWindow, {
        properties: ['openFile', 'multiSelections'],
        filters: [
            { name: 'Images', extensions: ['jpg', 'jpeg', 'png', 'gif', 'bmp'] },
            { name: 'PDFs', extensions: ['pdf'] },
            { name: 'Text Files', extensions: ['txt', 'md'] },
            { name: 'All Files', extensions: ['*'] }
        ]
    });

    return result.filePaths;
});

ipcMain.handle('get-backend-url', () => {
    return BACKEND_URL;
});

console.log('Electron app initialized');
console.log(`Connecting to backend at: ${BACKEND_URL}`);
