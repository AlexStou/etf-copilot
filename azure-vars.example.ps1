# Template: copy to azure-vars.ps1 (git-ignored) and fill in your own names.
# Loads the Azure names and secrets for the deployment commands in DEPLOY.md.
# Run in each new terminal before those commands:   . .\azure-vars.ps1
# (the dot and space at the start matter: they keep the variables in your terminal)
#
# No secrets are stored in this file. Keys come from Azure, the database password
# is typed in, and the file is ignored by git anyway.

$SUFFIX        = "1234"                     # any 4 digits; keeps names unique in Azure
$RG            = "etf-copilot-rg"
$LOCATION      = "polandcentral"            # region that worked in DEPLOY.md step 2
$ACR           = "etfcopilot$SUFFIX"          # registry name, unique in Azure
$PG            = "etf-db-$SUFFIX-$LOCATION"   # database server that was created in step 2
$ENVNAME       = "etf-copilot-env"
$APP           = "etf-copilot"
$JOB           = "etf-copilot-refresh"
$TAG           = "v1"
$AOAI_RG       = "<resource group of your Azure OpenAI resource>"
$AOAI_RESOURCE = "<name of your Azure OpenAI resource>"   # az cognitiveservices account list -o table

# Endpoint and model names from .env (the key in .env is not read)
Get-Content .env | ForEach-Object {
  if ($_ -match '^(AZURE_OPENAI_ENDPOINT|AZURE_OPENAI_CHAT_DEPLOYMENT|AZURE_OPENAI_EMBEDDING_DEPLOYMENT)=(.*)$') {
    Set-Variable -Name $matches[1] -Value $matches[2].Trim().Trim('"')
  }
}

# Keys straight from Azure, never shown on screen
$AOAI_KEY = az cognitiveservices account keys list -g $AOAI_RG -n $AOAI_RESOURCE --query key1 -o tsv
$ACR_PASS = az acr credential show -n $ACR --query "passwords[0].value" -o tsv

# Database password: typed in (hidden), only needed when DB_URL is used
$secure  = Read-Host "PostgreSQL password (Enter to skip)" -AsSecureString
$PG_PASS = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
  [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
if ($PG_PASS) {
  # Escaped, so characters like @ or : in the password can't break the URL.
  $DB_URL = "postgresql://etfadmin:$([uri]::EscapeDataString($PG_PASS))@$PG.postgres.database.azure.com:5432/etf?sslmode=require"
}

"Loaded: $RG | $ACR | $PG | $LOCATION | Azure OpenAI key: $($AOAI_KEY.Length -gt 0) | registry password: $($ACR_PASS.Length -gt 0) | DB_URL: $([bool]$DB_URL)"
