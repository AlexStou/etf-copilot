# Deploying ETF Copilot to Azure

This is the procedure the live deployment was built with (Windows, PowerShell, an
**Azure for Students** subscription). Every error met along the way is in
[Troubleshooting](#troubleshooting).

```
 visitor ──HTTPS──► Container App (Django + gunicorn, scales to zero)     Poland Central
                        │              │
                        │              └──► Azure OpenAI (gpt-5-mini, text-embedding-3-small)
                        ▼                                                  Sweden Central
                 PostgreSQL Flexible Server  ◄── Container Apps Job (`etf-copilot refresh`,
                 market data, document index,     Mon–Fri 22:30 UTC): ECB, Yahoo, Shiller
                 conversations                    data, issuer PDFs → embeddings
```

One Docker image serves both: started normally it runs the website, and the job runs it
with the command `etf-copilot refresh`. Images are stored in Azure Container Registry.

## Costs

| Resource | Setting | Cost |
|---|---|---|
| Container App | 0.5 vCPU / 1 GiB, min 0 replicas | Bills only while serving; a demo stays within the monthly free grant |
| Container Apps Job | a few minutes per weekday | Within the same free grant |
| PostgreSQL Flexible Server | Burstable B1ms, 32 GB | About $13–15/month unless your offer covers it; check Cost analysis |
| Container Registry | **Basic** | About $5/month |
| Log Analytics | created with the environment | First 5 GB/month free |
| Azure OpenAI | gpt-5-mini + text-embedding-3-small | About 1 cent per question |

On Azure for Students all of this comes out of the $100 credit, with no card charged.
The website limits usage so a public link can't drain it: 20 questions per visitor per hour
and 300 per day for the whole site (`CHAT_LIMIT_PER_HOUR`, `CHAT_LIMIT_PER_DAY`).

## 0. Tools

```powershell
winget install -e --id Microsoft.AzureCLI
winget install -e --id Docker.DockerDesktop
winget install --id=astral-sh.uv -e
```

Docker Desktop needs WSL 2. If it says *WSL not installed*: open PowerShell **as
administrator**, run `wsl --install --no-distribution`, restart the PC, start Docker
Desktop and wait for *Engine running*. Then **close and reopen VS Code** (it keeps the old
PATH) and check `az version` and `docker version` (both Client and Server).

Azure's image builder (ACR Tasks) is switched off on free and student subscriptions,
which is why the image is built locally with Docker.

```powershell
az login
az extension add --name containerapp --upgrade      # "preview only" message is normal
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights
az provider register --namespace Microsoft.ContainerRegistry
az provider register --namespace Microsoft.DBforPostgreSQL
```

**Allowed regions.** Student subscriptions may only deploy to a few regions:

```powershell
az policy assignment list --query "[].{name:displayName, params:parameters}" -o json
```

Pick one from `listOfAllowedLocations` for everything below. Azure OpenAI can stay in its
own region; the app reaches it over HTTPS.

## 1. Names and secrets: `azure-vars.ps1`

Every new terminal starts without variables, so they live in a script. Copy the template
once and fill in your names (`azure-vars.ps1` is git-ignored):

```powershell
copy azure-vars.example.ps1 azure-vars.ps1
```

Then, in every new terminal, from the project folder:

```powershell
. .\azure-vars.ps1      # the dot and space matter
```

It reads the endpoint and model names from `.env`, fetches the keys from Azure (never shown
on screen) and asks for the database password, typed hidden. It ends with a line like
`Loaded: ... Azure OpenAI key: True | registry password: True | DB_URL: True`.
Before step 2 the registry and database don't exist yet: press Enter at the password
prompt and ignore the `False` values.

## 2. PostgreSQL

Create a password (letters and digits only), then try the allowed regions until one has
capacity. Each region gets its own server name: a failed attempt reserves the name in that
region.

```powershell
$PG_PASS = -join ((48..57) + (65..90) + (97..122) | Get-Random -Count 24 | ForEach-Object {[char]$_}) + "Aa1"

foreach ($r in "polandcentral", "swedencentral", "spaincentral") {   # your allowed regions
  $name = "etf-db-$SUFFIX-$r"
  az postgres flexible-server create `
    --resource-group $RG --name $name --location $r `
    --tier Burstable --sku-name Standard_B1ms --storage-size 32 --version 16 `
    --admin-user etfadmin --admin-password $PG_PASS `
    --public-access 0.0.0.0 --yes -o none
  if ($LASTEXITCODE -eq 0) { $LOCATION = $r; $PG = $name; "Created $PG in $r"; break }
}

az postgres flexible-server db create --resource-group $RG --server-name $PG --name etf -o table
$PG_PASS | Set-Clipboard     # paste it into your password manager now
```

Put the server name and region that worked into `azure-vars.ps1`, then reload it with
`. .\azure-vars.ps1` and paste the password at the prompt.

`--public-access 0.0.0.0` allows connections only from Azure services, not the internet.

## 3. Registry and image

```powershell
az acr create --resource-group $RG --name $ACR --location $LOCATION --sku Basic --admin-enabled true -o table
az acr login --name $ACR

docker build -t "$ACR.azurecr.io/etf-copilot:$TAG" .
docker push "$ACR.azurecr.io/etf-copilot:$TAG"
az acr repository show-tags --name $ACR --repository etf-copilot -o table    # shows the tag
```

Optional test on your PC before pushing, with your local data (http://localhost:8000):

```powershell
docker run --rm -p 8000:8000 --env-file .env -v "${PWD}\data:/app/data" `
  -e DJANGO_DEBUG=false -e DJANGO_SECRET_KEY=local-test -e DJANGO_ALLOWED_HOSTS=localhost `
  "$ACR.azurecr.io/etf-copilot:$TAG"
```

## 4. Environment and website

Reload the variables first (`. .\azure-vars.ps1`) so `$ACR_PASS` exists.

```powershell
# WorkloadProfiles = a standard environment. Without it, newer CLI versions create an
# "express" environment, which supports neither jobs nor the registry login used here.
az containerapp env create --name $ENVNAME --resource-group $RG --location $LOCATION `
  --environment-mode WorkloadProfiles -o none

$DJANGO_KEY = -join ((48..57) + (65..90) + (97..122) | Get-Random -Count 50 | ForEach-Object {[char]$_})

az containerapp create `
  --name $APP --resource-group $RG --environment $ENVNAME `
  --image "$ACR.azurecr.io/etf-copilot:$TAG" --registry-server "$ACR.azurecr.io" `
  --registry-username $ACR --registry-password $ACR_PASS `
  --ingress external --target-port 8000 `
  --cpu 0.5 --memory 1.0Gi --min-replicas 0 --max-replicas 1 `
  --secrets "db-url=$DB_URL" "aoai-key=$AOAI_KEY" "django-key=$DJANGO_KEY" `
  --env-vars "DATABASE_URL=secretref:db-url" "AZURE_OPENAI_API_KEY=secretref:aoai-key" `
             "DJANGO_SECRET_KEY=secretref:django-key" "DJANGO_DEBUG=false" `
             "AZURE_OPENAI_ENDPOINT=$AZURE_OPENAI_ENDPOINT" "AZURE_OPENAI_CHAT_DEPLOYMENT=$AZURE_OPENAI_CHAT_DEPLOYMENT" `
             "AZURE_OPENAI_EMBEDDING_DEPLOYMENT=$AZURE_OPENAI_EMBEDDING_DEPLOYMENT" "LLM_PROVIDER=azure_openai" `
  -o none

$FQDN = az containerapp show -n $APP -g $RG --query properties.configuration.ingress.fqdn -o tsv
az containerapp update -n $APP -g $RG `
  --set-env-vars "DJANGO_ALLOWED_HOSTS=$FQDN" "DJANGO_CSRF_TRUSTED_ORIGINS=https://$FQDN" -o none
"Website: https://$FQDN"
```

The site works immediately, but answers "No market data yet" until step 5 has run.
After a pause the first request takes 10–20 seconds while the app wakes up.

## 5. Nightly data refresh

```powershell
az containerapp job create `
  --name $JOB --resource-group $RG --environment $ENVNAME `
  --trigger-type Schedule --cron-expression "30 22 * * 1-5" `
  --replica-timeout 1800 --replica-retry-limit 1 --parallelism 1 --replica-completion-count 1 `
  --image "$ACR.azurecr.io/etf-copilot:$TAG" --registry-server "$ACR.azurecr.io" `
  --registry-username $ACR --registry-password $ACR_PASS `
  --cpu 0.5 --memory 1.0Gi `
  --command "etf-copilot" --args "refresh" `
  --secrets "db-url=$DB_URL" "aoai-key=$AOAI_KEY" `
  --env-vars "DATABASE_URL=secretref:db-url" "AZURE_OPENAI_API_KEY=secretref:aoai-key" `
             "AZURE_OPENAI_ENDPOINT=$AZURE_OPENAI_ENDPOINT" "AZURE_OPENAI_EMBEDDING_DEPLOYMENT=$AZURE_OPENAI_EMBEDDING_DEPLOYMENT" `
             "LLM_PROVIDER=azure_openai" -o none

az containerapp job start --name $JOB --resource-group $RG -o none     # first run now
```

After 3–5 minutes the newest run should show `Succeeded`:

```powershell
az containerapp job execution list --name $JOB --resource-group $RG `
  --query "[].{name:name, status:properties.status, start:properties.startTime}" -o table
```

`refresh` = `ingest` + download the PDFs + index new or changed PDFs. If one source fails,
yesterday's data stays and the run is marked failed so you notice. PDFs you saved by hand
(`data/docs/manual`) aren't in the image; index them once from your PC with `DATABASE_URL`
pointing at Azure, after allowing your IP:
`az postgres flexible-server firewall-rule create -g $RG -n $PG --rule-name my-pc --start-ip-address <IP> --end-ip-address <IP>`
(delete the rule afterwards).

## 6. Check and logs

```powershell
curl.exe "https://$FQDN/healthz"                                  # prints: ok
az containerapp logs show -n $APP -g $RG --tail 60 --format text  # website
az containerapp job logs show -n $JOB -g $RG --container $JOB --tail 50   # last job run
```

With `DEBUG` off, errors show as "Server Error (500)" in the browser; the website log has
the full traceback.

## 7. Updating after code changes

```powershell
$TAG = "v2"     # a new tag each time, so Azure notices the change
docker build -t "$ACR.azurecr.io/etf-copilot:$TAG" .
docker push "$ACR.azurecr.io/etf-copilot:$TAG"
az containerapp update -n $APP -g $RG --image "$ACR.azurecr.io/etf-copilot:$TAG" -o none
az containerapp job update -n $JOB -g $RG --image "$ACR.azurecr.io/etf-copilot:$TAG" -o none
```

Then set `$TAG` in `azure-vars.ps1` to the new tag. Django migrations run automatically
when the website starts. If you added a library, `uv.lock` changed too; the build fails if
`pyproject.toml` and `uv.lock` disagree (run `uv lock`).

## 8. Changing the database password

The database, the website and the job must always have the same password. Run this
**once** and wait for the last line before typing anything else:

```powershell
$PG_PASS = -join ((48..57) + (65..90) + (97..122) | Get-Random -Count 24 | ForEach-Object {[char]$_}) + "Aa1"
az postgres flexible-server update -g $RG -n $PG -p $PG_PASS -o none
$DB_URL = "postgresql://etfadmin:$PG_PASS@$PG.postgres.database.azure.com:5432/etf?sslmode=require"
az containerapp secret set -n $APP -g $RG --secrets "db-url=$DB_URL" -o none
az containerapp job secret set -n $JOB -g $RG --secrets "db-url=$DB_URL" -o none
$REV = az containerapp show -n $APP -g $RG --query properties.latestRevisionName -o tsv
az containerapp revision restart -n $APP -g $RG --revision $REV -o none
$PG_PASS | Set-Clipboard
"Done: same password everywhere, copied to the clipboard"
```

Never print the password in the terminal or paste it into chats or issues.

## 9. Budget and costs

Portal → **Cost Management** → **Budgets** → **Add**: e.g. $10/month, alerts at 50% and
100%. After a few days, **Cost analysis** (grouped by resource) shows what each part costs.

## Pausing and removing

```powershell
az postgres flexible-server stop -g $RG -n $PG    # pause the database (restarts itself after 7 days)
az postgres flexible-server start -g $RG -n $PG
```

Remove everything created here (Azure OpenAI is in another resource group and stays):

```powershell
az group delete -n $RG --yes
```

## Troubleshooting

| Error | Cause and fix |
|---|---|
| `az` / `docker` / `uv` not recognized right after installing | The terminal has the old PATH: close and reopen VS Code. |
| Docker: *WSL not installed* | `wsl --install --no-distribution` in an administrator PowerShell, restart. |
| `RequestDisallowedByPolicy` / region not allowed | Use a region from the *Allowed resource deployment regions* policy (step 0). |
| `RegionalAllocationFailed` | That region has no capacity for B1ms right now: try the next allowed region (step 2 does this). |
| `InvalidResourceLocation ... already exists in location` | A failed create reserved the name in another region: use a new name per region. |
| `ExpressRegistrySystemIdentityNotSupported` / `ExpressSystemAssignedIdentityNotSupported` | The environment was created as *express*: delete it and create it with `--environment-mode WorkloadProfiles`. |
| `argument --name/-n: expected one argument` | New terminal, empty variables: run `. .\azure-vars.ps1`. |
| Job log: `failed to resolve host 'something@server...'` | The password contains `@` and broke the URL. Use a letters-and-digits password (step 8); `azure-vars.ps1` also escapes it. |
| Website 500, log: `password authentication failed` | Database and app have different passwords: run step 8 once. |
| `Bad Request (400)` | `DJANGO_ALLOWED_HOSTS` doesn't match the address: rerun the `update` at the end of step 4. |
| `CSRF verification failed` | `DJANGO_CSRF_TRUSTED_ORIGINS` must be `https://` + the address. |
| "No market data yet" in the chat | No successful refresh yet: check step 5. |
| First answer very slow | The app was asleep (scale to zero); later answers are normal. |
