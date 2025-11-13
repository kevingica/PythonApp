export REPOS_ROOT=/tmp/rag/repos                                                        
export CHROMA_DIR=/tmp/rag/chroma
export DEFAULT_BRANCH=main
export SSH_KEY_PATH=~/.ssh/id_rsa
export OLLAMA_BASE=http://localhost:11434
export OLLAMA_MODEL=llama3.1:8b
export EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
gunicorn -k uvicorn.workers.UvicornWorker -w 2 app:app --bind 0.0.0.0:8000 --timeout 120

ollama serve

curl -X POST http://localhost:8000/projects -H "Content-Type: application/json" -d '{
  "name":"app1",
  "repo_url":"https://github.com/kevingica/app1.git",
  "branch":"main"
}'
{"project_id":"app1","commit":"2e82fe18157e3b7f3682ec230e52afb5df8a0e49","indexed_chunks":18}%                                                                                                                                                                               

curl -X POST http://localhost:8000/projects -H "Content-Type: application/json" -d '{
  "name":"app2",
  "repo_url":"git@github.com:kevingica/app2.git",    
  "branch":"main"
}'
{"project_id":"app2","commit":"1ed017e2af284c729a11f25d24976ca67cb430ab","indexed_chunks":14}%                                                                                                                                                                               

curl http://localhost:8000/projects
{"app1":{"repo_url":"https://github.com/kevingica/app1.git","branch":"main","last_indexed_commit":"2e82fe18157e3b7f3682ec230e52afb5df8a0e49","token":null},"app2":{"repo_url":"git@github.com:kevingica/app2.git","branch":"main","last_indexed_commit":"1ed017e2af284c729a11f25d24976ca67cb430ab","token":null}}

curl http://localhost:8000/projects/app1/reindex

curl http://localhost:8000/projects/app2/reindex

curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"q":"What if I want to add update api?","projects":["app1","app2"]}' | jq

curl -X POST "http://localhost:8000/projects/app1/suggest-docs"

export GITHUB_TOKEN=xxxx
curl -X POST "http://localhost:8000/projects/app1/suggest-docs?create_pr=true&owner_repo=kevingica/app1"
