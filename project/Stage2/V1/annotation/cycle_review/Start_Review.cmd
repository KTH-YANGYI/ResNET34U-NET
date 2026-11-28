@echo off
cd /d "%~dp0"
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $url='http://127.0.0.1:8767'; try { Invoke-RestMethod ($url+'/api/state') -TimeoutSec 2 | Out-Null } catch { Start-Process -FilePath python -ArgumentList '-B serve_review.py' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden; $ready=$false; for($i=0; $i -lt 20 -and !$ready; $i++){ Start-Sleep -Milliseconds 300; try { Invoke-RestMethod ($url+'/api/state') -TimeoutSec 1 | Out-Null; $ready=$true } catch {} }; if (!$ready) { throw 'Review server could not start. Run python serve_review.py in this folder to see the error.' } }; Start-Process $url"
if errorlevel 1 pause
