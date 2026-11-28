@echo off
cd /d "%~dp0..\cycle_review"
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $url='http://127.0.0.1:8768'; try { $state=Invoke-RestMethod ($url+'/api/state') -TimeoutSec 1 } catch { Start-Process -FilePath python -ArgumentList '-B serve_review.py --independent' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden; for($i=0; $i -lt 20 -and !$state; $i++){ Start-Sleep -Milliseconds 300; try { $state=Invoke-RestMethod ($url+'/api/state') -TimeoutSec 1 } catch {} } }; if (!$state.manual_only) { throw 'Independent review could not start. Run python -B serve_review.py --independent from the cycle_review folder.' }; Start-Process $url"
if errorlevel 1 pause
