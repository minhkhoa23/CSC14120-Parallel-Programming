param([Parameter(Mandatory = $true)][string]$Document)

# MiKTeX fails when PATH contains a file instead of a directory.
$env:Path = (($env:Path -split ';') | Where-Object {
    $_ -and -not (Test-Path -LiteralPath $_ -PathType Leaf)
}) -join ';'

& pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error -file-line-error $Document
exit $LASTEXITCODE
