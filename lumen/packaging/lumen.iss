; Inno Setup script for the Windows installer (Lumen-<version>-Windows-Setup.exe).
; Built by the GitHub workflow after PyInstaller:  iscc /DAppVersion=0.9.0 packaging\lumen.iss
; Installs for the current user only (no administrator rights needed) into %LOCALAPPDATA%\Programs\Lumen.
; Your library (~\.lumen) is left in place on uninstall.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{7C2E5D1A-3B8F-4E69-9A0C-6F1D2B7E4A35}
AppName=Lumen
AppVersion={#AppVersion}
AppVerName=Lumen {#AppVersion}
AppPublisher=Lumen
DefaultDirName={localappdata}\Programs\Lumen
DefaultGroupName=Lumen
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=dist
OutputBaseFilename=Lumen-{#AppVersion}-Windows-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\Lumen.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "autostart"; Description: "Start Lumen when I sign in to Windows"; GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "dist\Lumen\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Lumen"; Filename: "{app}\Lumen.exe"
Name: "{autodesktop}\Lumen"; Filename: "{app}\Lumen.exe"; Tasks: desktopicon
Name: "{userstartup}\Lumen"; Filename: "{app}\Lumen.exe"; Tasks: autostart

[Run]
Filename: "{app}\Lumen.exe"; Description: "Open Lumen now"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{cmd}"; Parameters: "/C taskkill /IM Lumen.exe /F"; Flags: runhidden; RunOnceId: "StopLumen"
