$CLIENT_ID = "20078"
$CLIENT_SECRET = "J9CPfDi4vd90R6PZtQ5izrE2Bgt5DUnnWrhj58VL"
$REDIRECT = "https://127.0.0.1:8777/da_callback"

$code = Read-Host "Paste code"

$r = Invoke-RestMethod -Method Post -Uri "https://www.donationalerts.com/oauth/token" -Body @{
    grant_type    = "authorization_code"
    client_id     = $CLIENT_ID
    client_secret = $CLIENT_SECRET
    redirect_uri  = $REDIRECT
    code          = $code
}

$r | ConvertTo-Json | Out-File -Encoding utf8 da_tokens.json
Write-Host "Done! Tokens saved to da_tokens.json"
Read-Host "Press Enter"