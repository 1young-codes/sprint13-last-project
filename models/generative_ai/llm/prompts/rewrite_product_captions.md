# Rewrite Mode

current_captions는 고칠 원고다. 사실의 근거는 원래 상품 정보만 사용한다. 원고가 비어 있으면 새로 쓴다.
target이 product_photo면 product_caption만, usage_example이면 usage_caption만, both이면 두 글을 고친다.
revision_request의 말투·길이 요청을 저장한 말투보다 우선한다. 말투 변경은 도입과 문장 흐름에도 반영한다. 수정 요청이 없으면 같은 사실을 다른 표현으로 전한다.
수정 대상이 아닌 원고는 중복을 피하는 데만 참고한다. 예전 요청에서 usage_example만 있다면 쉼표나 가운뎃점으로 구분된 각 항목의 표현을 보존한다.
