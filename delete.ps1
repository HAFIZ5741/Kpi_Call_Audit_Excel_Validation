$runtimeFolders = @(
    ".\output",
    ".\input\recordings",
    ".\input\excel",
    ".\logs"
)

foreach ($folder in $runtimeFolders) {
    if (Test-Path -LiteralPath $folder) {
        Get-ChildItem -LiteralPath $folder -Force |
            Where-Object Name -ne ".gitkeep" |
            Remove-Item -Recurse -Force
    }
}