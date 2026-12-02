# 인스타그램 로그인 연결: 조사 결과와 한계

화면의 "인스타그램 연결"을 실제 로그인으로 이을 수 있는지 조사한 결과입니다 (AD-54, 2026년 11월 30일~12월 2일).

## 결론

이번 프로젝트에서는 실제 로그인을 붙이지 않습니다. 게시는 지금처럼 팀 시연용 계정 하나로 합니다 ([api-spec의 게시 항목](api-spec.md#post-jobsjob_idpublish)).

이유는 세 가지입니다.

1. 로그인 뒤 돌아올 주소를 Meta 대시보드에 등록해야 하는데, `localhost` 주소는 등록되지 않습니다. 인터넷에서 열리는 우리 HTTPS 주소가 있어야 합니다.
2. 그런 주소를 만들려면 외부 터널 서비스를 쓰거나 VM 포트를 인터넷에 열어야 합니다. 앞의 것은 가이드 밖 도구이고, 뒤의 것은 우리 팀 규칙(포트를 인터넷 전체에 열지 않기)에 어긋납니다.
3. 붙이더라도 로그인할 수 있는 것은 우리 테스트 계정뿐입니다. 처음 보는 사장님의 계정을 받으려면 앱 심사와 사업자 인증이 필요해서 프로젝트 기간 안에는 어렵습니다.

## 지금 방식

| | 지금 (팀 시연 계정) | 실제 로그인 |
| --- | --- | --- |
| 누구 계정에 올리나 | 팀 시연용 계정 하나 | 로그인한 사장님의 계정 |
| 토큰 | 대시보드에서 한 번 발급해 서버에만 보관 | 로그인할 때마다 계정별로 발급 |
| 화면의 "인스타그램 계정 연결하기" | 로그인 없이 연결된 것으로 표시 (`frontend/src/api/authApi.js`) | Meta 로그인 화면으로 이동 |
| 앱 심사 | 필요 없음 | 우리 계정 밖이면 필요 |

서비스가 사장님의 인스타그램 아이디나 비밀번호를 직접 받는 일은 어느 방식에서도 없습니다.

화면의 시작하기 안내에는 "인스타그램의 공식 로그인 화면으로 이동합니다"라고 적혀 있습니다. 실제 로그인을 붙이지 않으므로, 이 문구를 시연 방식에 맞게 고칠지는 화면 담당과 정합니다.

## 실제 로그인의 순서

우리 앱은 Meta의 새 방식(Instagram API with Unified Login)을 씁니다. 붙인다면 순서는 아래와 같습니다.

1. 화면이 사용자를 `https://www.facebook.com/dialog/oauth`로 보냅니다. 주소에 앱 ID(`client_id`), 설정 ID(`config_id`), 돌아올 주소(`redirect_uri`), `response_type=code`를 붙입니다.
2. 사용자가 인스타그램이나 페이스북으로 로그인하고, 연결할 비즈니스 포트폴리오와 계정을 고릅니다.
3. Meta가 사용자의 브라우저를 돌아올 주소로 보내면서 `code`를 붙여 줍니다.
4. 서버가 `graph.facebook.com`의 `oauth/access_token`에 앱 ID, 앱 시크릿, `code`를 보내 토큰을 받습니다. 앱 시크릿이 필요하므로 이 단계는 서버에서만 합니다.
5. 서버가 `/me/assigned_instagram_accounts`로 연결된 계정 번호와 이름을 읽습니다.
6. 그 계정 번호와 토큰으로 지금의 게시 순서(`serving/instagram_publish.py`)를 그대로 씁니다.

## 확인한 것

| 항목 | 결과 | 어떻게 확인했나 |
| --- | --- | --- |
| 돌아올 주소의 조건 | HTTPS여야 하고, 대시보드에 저장한 주소와 같아야 함 | 공식 문서 (get-started) |
| 돌아올 주소를 저장하는 곳 | 앱 대시보드 → Use cases → Manage messaging & content on Instagram → Customize → API setup with Unified login → 1. Configure your app → Redirect URL | 공식 문서, 대시보드 화면 (12/2) |
| `https://localhost:8504/instagram/callback` 저장 | 안 됨. "Enter a valid HTTPS URL, for example https://example.com/callback." | 대시보드에 직접 입력 (12/2) |
| `https://localhost/instagram/callback` 저장 | 안 됨. 같은 오류 | 대시보드에 직접 입력 (12/2) |
| 심사 없이 로그인할 수 있는 계정 | 앱에 역할이 있는 사람, 테스터로 넣은 우리 인스타그램 비즈니스 계정 (Standard Access) | 공식 문서 (eligibility-and-troubleshooting) |
| 그 밖의 계정 | 설정에 든 권한마다 Advanced Access(앱 심사)와 Live 모드가 필요. 대시보드는 심사를 내려면 사업자 인증이 필요하다고 안내함 | 공식 문서, 대시보드 화면 (11/26) |
| 로그인으로 받는 토큰 | 사장님 포트폴리오 소유의 시스템 사용자 토큰. 만료는 설정에서 정한 대로 | 공식 문서 (authentication) |

`localhost`를 돌아올 주소로 썼다는 다른 개발자의 기록이 있었지만, 우리 대시보드에서는 포트 번호가 있든 없든 저장되지 않았습니다. 돌아오는 것은 사용자의 브라우저라서 Meta가 우리 서버에 직접 접속할 필요는 없습니다. 그래도 대시보드가 `localhost`를 받지 않으므로 실제 도메인이 필요합니다.

## 확인하지 못한 것

- 실제 HTTPS 주소를 등록한 뒤 로그인 흐름이 끝까지 되는지. 주소를 등록하지 못해 로그인 자체를 해 보지 못했습니다.
- 설정에서 광고 권한을 빼고 게시 권한만 남길 수 있는지.
- 앱 심사에 걸리는 기간. 공식 문서에 나와 있지 않습니다.

## 붙이려면 필요한 일 (향후 과제)

1. 우리가 관리하는 도메인과 HTTPS 인증서를 준비하고, 화면을 그 주소로 엽니다.
2. 대시보드에 돌아올 주소를 저장합니다.
3. 서버에 주소 두 개를 만듭니다: 로그인을 시작하는 주소, 돌아와서 `code`를 토큰으로 바꾸는 주소.
4. 토큰을 계정별로 서버에 저장하고, 게시할 때 그 계정의 토큰을 씁니다. 지금은 서버에 토큰이 하나만 있습니다.
5. 화면의 "인스타그램 연결"을 로그인 시작 주소로 잇고, 돌아온 뒤 연결된 계정 이름을 보여 줍니다.
6. 우리 계정 밖의 사장님도 쓰게 하려면 사업자 인증과 앱 심사를 받고 앱을 Live 모드로 바꿉니다.

## 비밀 값

앱 시크릿과 토큰은 코드, 깃, 로그, 화면 응답, 채팅에 올리지 않습니다. 로그인을 붙이면 서버에 두는 비밀 값이 하나(앱 시크릿) 더 늘어납니다.

## 참고 문서

- [Instagram API with Unified Login: Get started](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login/get-started)
- [Instagram API with Unified Login: Authentication](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login/authentication)
- [Instagram API with Unified Login: Eligibility and troubleshooting](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login/eligibility-and-troubleshooting)
