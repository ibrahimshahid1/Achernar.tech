# Tauri + React

This template should help get you started developing with Tauri and React in Vite.

## Recommended IDE Setup

- [VS Code](https://code.visualstudio.com/) + [Tauri](https://marketplace.visualstudio.com/items?itemName=tauri-apps.tauri-vscode) + [rust-analyzer](https://marketplace.visualstudio.com/items?itemName=rust-lang.rust-analyzer)

## Installer and startup verification

The desktop window uses a black native background before the web UI starts. Normal title-bar decorations are drawn by the operating system. Use document fullscreen from the theme menu on engines that offer it. On macOS, Control–Command–F takes the whole window fullscreen and hides the title bar. The Night dimmer and Stop stay in the application.

The Windows installer embeds an offline WebView2 runtime installer for rigs without internet access. Build on Windows using the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) and run `pnpm exec tauri build --bundles nsis` from this directory. The bundled WebView2 installer increases the package size. [Tauri Windows installer options](https://v2.tauri.app/distribute/windows-installer/#webview2-installation-options)

Use an isolated Windows 10 or later VM snapshot without WebView2 to verify runtime installation. Disconnect its network, run the installer, and launch Achernar. Set Night and relaunch to inspect first paint, native chrome and fullscreen. Repeat when WebView2 is already present to verify the normal installed-runtime path.
