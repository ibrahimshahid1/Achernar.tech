# LAN HTTPS and installation

Serve the UI, Django relay and local daemon through one HTTPS origin on the rig computer. This setup supports the local image and telemetry sockets and lets the browser offer installation, wake lock and clipboard access when available.

## Start the rig services

Run Django under ASGI on `127.0.0.1:8000` and the daemon on `127.0.0.1:3030`. The relay uses Django Channels. If using the relay for commands, configure the daemon to register with that Django instance. Keep both services bound to loopback and restrict the proxy to your trusted rig network. The local daemon API and relay command interface do not require authentication.

## Build and serve the UI

From the repository root, build with same-origin URLs.

```sh
VITE_CLOUD_API=/api \
VITE_DAEMON_URL=/daemon/api/v1 \
VITE_DAEMON_WS=/daemon/ws/telemetry \
VITE_HARDWARE_TRANSPORT=daemon \
pnpm --dir achernar-frontend build
```

This uses direct commands to the rig. To use the Django relay for commands, build with `VITE_HARDWARE_TRANSPORT=django` and leave the relay rig on **Automatic rig** to keep the on-host preview and measurements. Pinning a relay rig suppresses the local sockets so its commands and another rig's images or measurements cannot appear together. Leave `VITE_CLOUD_WS` unset to derive the relay socket base from the page origin. Leave `VITE_CAMERA_PREVIEW_WS` unset to derive the image socket from the daemon API base.

In this Caddyfile example, replace `rig.example.test` with a name that clients resolve to the rig computer and `/path/to/dist` with the absolute path to `achernar-frontend/dist`. For Django production settings, include that hostname in `ALLOWED_HOSTS`.

```caddyfile
rig.example.test {
    tls internal

    @django path /api /api/* /ws /ws/*
    handle @django {
        reverse_proxy 127.0.0.1:8000
    }

    handle_path /daemon/* {
        reverse_proxy 127.0.0.1:3030
    }

    handle {
        root * /path/to/dist
        try_files {path} /index.html
        file_server
    }
}
```

The daemon handler strips `/daemon` before forwarding. Image and telemetry requests arrive at the daemon's `/api/v1/camera/stream` and `/ws/telemetry` with their WebSocket upgrades. [Caddy handle_path](https://caddyserver.com/docs/caddyfile/directives/handle_path) · [Caddy reverse_proxy](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy)

Validate the Caddyfile with `caddy validate --config Caddyfile` before starting Caddy. The `tls internal` option issues a certificate from Caddy's local authority. Install the public root CA certificate from that Caddy instance in each client device's trusted roots before opening the site. [Caddy local HTTPS](https://caddyserver.com/docs/automatic-https#local-https)

## Use from a client

1. Open `https://rig.example.test` and confirm the browser accepts the certificate.
2. Check that Settings shows **LAN · HTTPS proxy** and that Diagnostics reports a secure context. Open Observe to check the rig link and image source.
3. In Settings, switch out of Night and use **Install Achernar** when offered. Some browsers offer installation through their app, share or Add to Home Screen menu. Launch from the installed icon to use the standalone window. Browser installation varies by engine. [MDN installability](https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps/Guides/Making_PWAs_installable)
4. If installation is unavailable, use fullscreen from the theme menu where the browser supports the Fullscreen API. On small screens, Observe also offers an immersive layout. Use the device's auto-lock setting if screen wake lock is unavailable.

Run the separate browser engine checks from `achernar-frontend` with Node 20 or later.

```sh
pnpm exec playwright install webkit
pnpm exec playwright test --config playwright.webkit.config.ts
```

These advisory Playwright tests use an isolated production build and fixture endpoints. The run checks actual WebKit-rendered media pixels and capability fallbacks. Installer UI, native browser bars and device wake behavior should be checked on the target device.
