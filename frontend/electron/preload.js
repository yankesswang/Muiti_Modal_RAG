/**
 * Preload Script
 *
 * Securely exposes APIs to the renderer process
 */

const { contextBridge, ipcRenderer } = require('electron');

// Expose protected methods to renderer process
contextBridge.exposeInMainWorld('electronAPI', {
    // File selection dialogs
    selectFile: () => ipcRenderer.invoke('select-file'),
    selectFiles: () => ipcRenderer.invoke('select-files'),

    // Get backend URL
    getBackendUrl: () => ipcRenderer.invoke('get-backend-url'),

    // Platform info
    platform: process.platform
});

console.log('Preload script loaded');
