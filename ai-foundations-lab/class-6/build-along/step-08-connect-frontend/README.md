# Step 8 — Connect a browser interface

**Goal:** follow a browser action through the frontend API client to the backend route, then show the response.

Start backend and frontend using the root README. Upload `Grandma's Bag of Stories by Sudha Murthy.pdf`, then ask a question in the chat UI. Use browser developer tools → Network to inspect `POST /api/upload` and `POST /api/query`.

**Trace:** `frontend/src/components/UploadZone.tsx` calls `uploadDocument` in `frontend/src/lib/api.ts`; the page stores the returned `document_id`; `ChatInterface.tsx` sends it with `queryDocuments`; `MessageBubble.tsx` renders answer and sources.

**Student task:** draw this path, then change the displayed empty-state message or add a visible source page label. Follow the existing component patterns and keep API types aligned with `backend/app/models.py`.

**Production connection:** this step is the existing Next.js interface. The UI is already built; the learning task is to understand and make one small, observable frontend change after completing backend behavior.
