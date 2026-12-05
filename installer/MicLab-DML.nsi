Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"

!define APP_NAME "MicLab DirectML"
!define APP_VERSION "0.1.2"
!define APP_PUBLISHER "元宝的癫疯日记"
!define APP_URL "https://space.bilibili.com/3706939682850988"
!define ROOT "E:\CV\MicLab"

Name "${APP_NAME} ${APP_VERSION}"
BrandingText "${APP_NAME} · ${APP_PUBLISHER}"
OutFile "${ROOT}\installer\miclab-setup-${APP_VERSION}-dml.exe"
InstallDir "$PROGRAMFILES64\MicLab"
InstallDirRegKey HKLM "Software\MicLab" "InstallDir"
RequestExecutionLevel admin
SetCompressor /SOLID zlib
SetCompressorDictSize 32

!define MUI_ABORTWARNING
!define MUI_ICON "${ROOT}\src-tauri\icons\icon.ico"
!define MUI_UNICON "${ROOT}\src-tauri\icons\icon.ico"
!define MUI_FINISHPAGE_RUN "$INSTDIR\MicLab.exe"
!define MUI_FINISHPAGE_RUN_TEXT "启动 MicLab"
!define MUI_WELCOMEPAGE_TITLE "MicLab ${APP_VERSION}"
!define MUI_WELCOMEPAGE_TEXT "MicLab 实时变声与文件音色转换。$\r$\n$\r$\n本安装程序将为这台电脑的所有用户安装 MicLab，需要管理员权限。$\r$\n$\r$\n继续前请阅读并同意用户协议与免责声明。"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${ROOT}\LICENSE.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

VIProductVersion "0.1.2.0"
VIAddVersionKey /LANG=2052 "ProductName" "${APP_NAME}"
VIAddVersionKey /LANG=2052 "ProductVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=2052 "CompanyName" "${APP_PUBLISHER}"
VIAddVersionKey /LANG=2052 "FileDescription" "MicLab 安装程序"
VIAddVersionKey /LANG=2052 "LegalCopyright" "${APP_PUBLISHER}"

Section "MicLab" SecMain
  SectionIn RO
  SetShellVarContext all
  SetRegView 64
  SetOutPath "$INSTDIR"
  SetOutPath "$PLUGINSDIR"
  File /oname=7z.exe "C:\Program Files\7-Zip\7z.exe"
  File /oname=7z.dll "C:\Program Files\7-Zip\7z.dll"
  File /oname=payload-dml.7z "${ROOT}\installer\payload-dml.7z"
  SetOutPath "$INSTDIR"
  ExecWait '"$PLUGINSDIR\7z.exe" x "$PLUGINSDIR\payload-dml.7z" -o"$INSTDIR" -y' $0
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "安装文件解压失败（错误码 $0）。请确认安装目录有写入权限后重试。"
    Abort
  ${EndIf}

  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\MicLab"
  CreateShortCut "$SMPROGRAMS\MicLab\MicLab.lnk" "$INSTDIR\MicLab.exe"
  CreateShortCut "$SMPROGRAMS\MicLab\卸载 MicLab.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortCut "$DESKTOP\MicLab.lnk" "$INSTDIR\MicLab.exe"

  WriteRegStr HKLM "Software\MicLab" "InstallDir" "$INSTDIR"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "DisplayName" "MicLab"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "URLInfoAbout" "${APP_URL}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "DisplayIcon" "$INSTDIR\MicLab.exe"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "NoModify" 1
  WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab" "NoRepair" 1
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\App Paths\MicLab.exe" "" "$INSTDIR\MicLab.exe"
SectionEnd

Section "Uninstall"
  SetShellVarContext all
  SetRegView 64
  Delete "$DESKTOP\MicLab.lnk"
  Delete "$SMPROGRAMS\MicLab\MicLab.lnk"
  Delete "$SMPROGRAMS\MicLab\卸载 MicLab.lnk"
  RMDir "$SMPROGRAMS\MicLab"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\MicLab"
  DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\App Paths\MicLab.exe"
  DeleteRegKey HKLM "Software\MicLab"
  ; 用户配置、音色和历史记录在 %APPDATA%\MicLab，默认保留。
SectionEnd

