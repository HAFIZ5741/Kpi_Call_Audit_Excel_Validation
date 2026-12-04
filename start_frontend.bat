@echo off
setlocal
cd /d "%~dp0frontend" || goto :failed
where npm.cmd >nul 2>&1
if errorlevel 1 set "PATH=%TEMP%\call-audit-node\node-v22.14.0-win-x64;%PATH%"
where npm.cmd >nul 2>&1 || (
    echo npm.cmd is missing. Install Node.js with npm and run this launcher again.
    goto :failed
)
if not exist "node_modules\.bin\vite.cmd" (
    echo Installing frontend dependencies...
    call npm.cmd ci || goto :failed
)

rem Compare the listener's actual Node script path with this checkout's Vite.
powershell.exe -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$vite = (Resolve-Path 'node_modules/vite/bin/vite.js').Path;" ^
  "$owners = Get-NetTCPConnection -State Listen | Where-Object LocalPort -eq 5173 | Select-Object -ExpandProperty OwningProcess -Unique;" ^
  "$servers = foreach ($owner in $owners) {" ^
  "  $proc = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $owner);" ^
  "  if ($proc.Name -ne 'node.exe' -or $proc.CommandLine -notmatch '^\s*(?:\x22[^\x22]+\x22|\S+)\s+(?:\x22([^\x22]+)\x22|(\S+))') { throw 'Port 5173 belongs to another process.' }" ^
  "  $scriptPath = $Matches[1] + $Matches[2];" ^
  "  if (-not [IO.Path]::IsPathRooted($scriptPath) -or [IO.Path]::GetFullPath($scriptPath) -ne $vite) { throw 'Port 5173 is in use by a different application.' }" ^
  "  Get-Process -Id $owner;" ^
  "}; foreach ($server in $servers) { Write-Host 'Restarting the frontend...'; $server.Kill(); $server.WaitForExit() }"
if errorlevel 1 goto :failed

echo Starting Call Audit at http://127.0.0.1:5173/
call npm.cmd start -- --open
if errorlevel 1 goto :failed
exit /b 0

:failed
echo Frontend launcher stopped. Check the message above.
pause
exit /b 1
