# Repo Notes & Server Deployment Conventions (`textsum_book`)

## Server Deployment Workflow
- Code on the B200 server is updated by downloading a repository `.zip` archive and running `unzip -o` (there is **no `.git/` directory** on the server).
- All scripts, runners, and evaluation harnesses **must** tolerate running outside a Git repository (wrap `git rev-parse` with `stderr=subprocess.DEVNULL` and fallback cleanly instead of failing).
- Do not assume `git pull` works on the server; after committing/pushing locally, instruct the user to download the zip and `unzip -o` on the server.

## B200 Server Environment Defaults
- **Repo path on server:** `/workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main`
- **BGE-M3 path:** `/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3`
- **Served endpoints (externally managed):**
  - `THINK_SERVER=http://localhost:8180` (`summ-8b`)
  - `DECIDER_URL=http://localhost:8300` (`jev-8b-r2`)
  - `BOOKSUM_API_URL=http://localhost:8000` (`booksum-v3`)
- **Dataset paths:**
  - `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/`
  - `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL/` (fallback `CONSTROVERSIAL/` handled automatically by `run_b200_suite.sh`)
- **Production benchmark systems:** skip `anhha_acc` by passing:
  `--systems "booksum_v3,summ_infer,summ_infer_decider,anhha_think,truncate_ss"`
