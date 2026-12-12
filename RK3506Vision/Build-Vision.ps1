# PowerShell 7, Zig 0.13.0. Pass -OpenCV an extracted ARM SDK directory
# or the reference opencv-4.12.0-armv7-musleabihf-static.tar.gz archive.
param(
    [string]$OpenCV = $env:RK3506_OPENCV,
    [string]$Zig = 'zig',
    [ValidateSet('All','Service','Row','RowEval','PairTest')]
    [string]$Target = 'All'
)
$ErrorActionPreference = 'Stop'
if (!$OpenCV) { throw 'Specify -OpenCV or set RK3506_OPENCV to the ARM OpenCV SDK.' }
$inputPath = Get-Item -LiteralPath $OpenCV
$zigExe = (Get-Command $Zig -CommandType Application -ErrorAction Stop).Source
if ((& $zigExe version) -ne '0.13.0') { throw 'Zig 0.13.0 required' }

function New-BuildDirectory([string]$Parent, [string]$Name) {
    $path = Join-Path $Parent $Name
    $dir = [IO.Directory]::CreateDirectory($path)
    if ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked directory: $path" }
    return $dir.FullName
}

$dest = New-BuildDirectory $PSScriptRoot 'build'
$scratch = New-BuildDirectory $dest ([guid]::NewGuid().ToString('N'))
if ($inputPath.PSIsContainer) {
    $sdk = $inputPath.FullName
} else {
    $expected = 'D3F85AD89E1CFBC574C5899DF192EC319334A68638B2FF3A4073FA56BBFCFB60'
    if ((Get-FileHash -LiteralPath $inputPath.FullName).Hash -ne $expected) { throw 'SDK hash mismatch' }
    $sdk = New-BuildDirectory $scratch 'sdk'
    & tar -xzf $inputPath.FullName -C $sdk
    if ($LASTEXITCODE -ne 0) { throw 'Could not extract the verified OpenCV SDK' }
}
if (!(Test-Path -LiteralPath "$sdk/include/opencv4/opencv2/core.hpp")) { throw 'Missing OpenCV headers' }

function Build-VisionExecutable([string]$Name) {
    $out = Join-Path $scratch $Name
    & $zigExe c++ -std=c++17 -target arm-linux-musleabihf -mcpu=cortex_a7 -O3 -s -static `
        "-I$sdk/include/opencv4" (Join-Path $PSScriptRoot "$Name.cpp") `
        "-L$sdk/lib" "-L$sdk/lib/opencv4/3rdparty" `
        -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -ltegra_hal -llibjpeg-turbo -lzlib -o $out
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed for $Name" }
    $elf = [IO.File]::ReadAllBytes($out)
    if ($elf.Length -lt 52 -or [BitConverter]::ToUInt32($elf, 0) -ne 0x464c457f -or
        $elf[4] -ne 1 -or $elf[5] -ne 1 -or [BitConverter]::ToUInt16($elf,18) -ne 40 -or
        -not ([BitConverter]::ToUInt32($elf,36) -band 0x400)) { throw "Invalid ARM hard-float ELF: $Name" }
    $ph = [BitConverter]::ToUInt32($elf,28)
    $stride = [BitConverter]::ToUInt16($elf,42)
    $count = [BitConverter]::ToUInt16($elf,44)
    for ($i=0; $i -lt $count; $i++) {
        if ([BitConverter]::ToUInt32($elf, $ph + $i*$stride) -in @(2,3)) {
            throw "Unexpected dynamic dependency in $Name"
        }
    }
    $final = Join-Path $dest $Name
    [IO.File]::Move($out, $final, $true)
    Get-FileHash -LiteralPath $final | Format-List Hash,Path
}

$oldEnv = @{}
try {
    foreach ($name in @('TEMP','TMP','TMPDIR','ZIG_GLOBAL_CACHE_DIR','ZIG_LOCAL_CACHE_DIR')) {
        $oldEnv[$name] = [Environment]::GetEnvironmentVariable($name)
        $dir = New-BuildDirectory $dest $name
        [Environment]::SetEnvironmentVariable($name, $dir)
    }
    if ($Target -in @('All','Service','Row')) { Build-VisionExecutable 'vision_service' }
    if ($Target -in @('All','RowEval','Row')) { Build-VisionExecutable 'row_eval' }
    if ($Target -in @('All','PairTest')) {
        foreach ($test in @('test_pair_motion','test_pair_replay','test_uart_row')) {
            Build-VisionExecutable $test
        }
    }
    [IO.File]::Copy("$PSScriptRoot/digit-templates.jpg", "$scratch/digit-templates.jpg")
    [IO.File]::Move("$scratch/digit-templates.jpg", "$dest/digit-templates.jpg", $true)
} finally {
    foreach ($name in $oldEnv.Keys) { [Environment]::SetEnvironmentVariable($name, $oldEnv[$name]) }
}
