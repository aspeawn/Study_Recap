# 2026-12-28 학습 정리 — LangChain 프롬프트 템플릿과 LCEL

> 세션 요약: `09_langchain`에서 LangSmith 추적 설정, 프롬프트 템플릿, LCEL 체인을 실습했다. 중괄호 누락과 변수 이름 오타를 여러 번 고치며 템플릿이 값을 채우는 방식을 익혔고, 홍보 문구와 해시태그를 동시에 만드는 병렬 체인까지 만들었다.
>
> 동작은 langchain-core 1.7.3, Python 3.14에서 가짜 모델(LLM 호출 없음)로 실행해 확인했다.

## 한눈에 보기

| 개념 | 태그 | 분류 | 이해도 | 한 줄 정의 |
|---|---|---|---|---|
| LCEL `\|`와 실행 메서드 (`Runnable`) | `#AI` `#설계` | 부족했던 개념 | 🔴 | `\|`는 순서대로 조립만 하고, 실행 방식은 호출한 메서드가 정한다 |
| 체인의 데이터 흐름과 타입 변화 | `#AI` | 부족했던 개념 | 🔴 | dict → `ChatPromptValue` → `AIMessage` → 문자열로 바뀐다 |
| `ChatPromptTemplate`과 플레이스홀더 | `#AI` `#Python` | 부족했던 개념 | 🔴 | 고정된 틀과 바뀌는 값을 분리하고 `{변수}` 자리에 값을 채운다 |
| `MessagesPlaceholder`와 대화 기록 | `#AI` | 새로 알게 된 개념 | 🟡 | 메시지 리스트가 통째로 들어갈 자리다 |
| `RunnableParallel` vs `batch` | `#AI` | 새로 알게 된 개념 | 🟡 | 입력 하나를 여러 체인에 / 여러 입력을 체인 하나에 |
| `with_fallbacks()` | `#AI` `#설계` | 질문한 내용 | 🟡 | 예외가 나면 미리 정한 대체 `Runnable`을 실행한다 |
| 이름을 찾는 시점과 객체 참조 | `#Python` | 새로 알게 된 개념 | 🟡 | 함수 안의 전역 이름은 호출할 때 찾고, 체인은 만들 때의 객체를 갖는다 |
| `config`와 LangSmith 추적 | `#AI` `#인프라` | 새로 알게 된 개념 | 🟡 | 실행에 이름, 태그, 메타데이터를 붙여 추적한다 |

> 이해도: 🔴 설명 못 함 / 🟡 대략 알지만 꼬리 질문에 막힘 / 🟢 내 말로 설명 가능
> 대화를 보고 매긴 잠정값이다. 최신 상태는 [INDEX.md](INDEX.md)에서 본다.

### 체인 하나가 실행되는 순서

```
menus[0] ─→ to_prompt_values ─→ promo_prompt ─────→ llm ───────→ StrOutputParser ─→ 문자열
  dict           dict          ChatPromptValue    AIMessage         본문만 추출
                               (LLM 호출 전)     (LLM 호출 후)
```

---

## 1. LCEL `|`와 실행 메서드 (Runnable Interface)

**분류:** 부족했던 개념 · **대화 맥락:** "`|`를 쓰면 어떻게 `invoke`가 자동으로 결정돼?"라고 질문
**태그:** `#AI` `#설계` · **이해도:** 🔴 · **복습:** 2026-12-29 → 2026-12-31 → 2027-01-04

### 한 줄 정의
LCEL(LangChain Expression Language)은 공통 규격인 `Runnable`을 따르는 컴포넌트들을 `|`로 이어, 앞의 출력이 뒤의 입력이 되는 체인을 만드는 문법이다.

### 30초 면접 답변
> "LCEL은 프롬프트, 모델, 파서를 `|`로 연결해 체인을 만드는 문법입니다. 이 컴포넌트들은 모두 `Runnable`이라는 같은 규격을 따르기 때문에 연결할 수 있어요. `|`는 조립만 하고 실행은 하지 않습니다. 완성된 체인에서 `invoke`를 부르면 한 번에, `stream`을 부르면 조각으로, `batch`를 부르면 여러 입력을 처리합니다. 그래서 체인을 한 번 만들어 두면 실행 방식마다 함수를 새로 짜지 않아도 됩니다."

### 깊이 파기
- **동작 원리:** `a | b`의 결과는 `RunnableSequence`이고, 이것도 `Runnable`이다. 그래서 체인에도 같은 메서드가 있고, 체인을 다른 체인에 다시 연결할 수도 있다.
- **메서드별 내부 동작:** `invoke`는 각 단계의 `invoke`를 차례로, `batch`는 각 단계의 `batch`를 차례로 호출한다. `stream`은 LLM이 만드는 조각을 다음 단계로 바로 흘려보낸다.
- **스트리밍의 조건:** 중간에 전체 입력을 기다리는 단계가 있으면 그 뒤로는 조각이 흐르지 않는다. 일반 함수를 감싼 `RunnableLambda`가 대표적이라, LLM 뒤에 둘 때 주의한다.
- **트레이드오프:** 단계가 일직선이면 짧고 읽기 쉽다. 조건 분기나 반복이 많아지면 일반 함수나 LangGraph가 더 알맞다.

### 비교: 직접 만든 함수 vs LCEL 체인

| 항목 | `ask()` 함수 | `prompt \| llm \| StrOutputParser()` |
|---|---|---|
| 실행 방식 | 안에 적은 `invoke`로 고정 | 부를 때 선택 |
| 스트리밍 | 함수를 새로 작성 | `chain.stream(...)` |
| 여러 입력 | 반복문이나 스레드를 직접 작성 | `chain.batch([...])` |

### 예시 (오늘 대화에서)
```python
chain = prompt | llm | StrOutputParser()  # 조립만 함. LLM 호출 없음

chain.invoke(values)            # 한 번에
chain.stream(values)            # 조각으로
chain.batch([values, values])   # 여러 입력

# invoke가 하는 일을 아주 단순하게 줄이면
def invoke(self, value):
    for step in self.steps:
        value = step.invoke(value)
    return value
```

### 내가 헷갈렸던 점
- 처음 생각: `|`를 쓰면 `invoke`가 자동으로 결정된다.
- 실제: `|`는 **무엇을 어떤 순서로** 실행할지만 정한다. **어떻게** 실행할지는 체인에서 부른 메서드가 정한다.
- 왜 헷갈렸나: 예제가 대부분 `chain.invoke()`만 써서 둘이 한 묶음처럼 보인다.

### 내 경험 (STAR)
> 예상 질문: "LCEL을 실제로 써 본 경험이 있나요?"

레스토랑 메뉴 데이터로 홍보 문구를 만드는 실습을 했습니다(S). 메뉴 원본을 프롬프트에 맞게 가공하고, 모델의 답변에서 텍스트만 꺼내야 했습니다(T). 가공 함수, 프롬프트, 모델, 출력 파서를 `|`로 연결해 체인으로 만들고, `steps`를 출력해 네 단계가 순서대로 들어 있는지 확인했습니다(A). 메뉴 딕셔너리만 넣으면 홍보 문구가 나오는 체인을 완성했습니다(R). `[직접 채우기: 느낀 점이나 개선한 점]`

### 나는 이렇게 설명했다
<!-- 위 답변을 보지 않고 내 말로 써 보기. 다 쓰면 "내가 쓴 설명 첨삭해줘"라고 요청 -->
>

### 공식 문서
[LangChain Reference - Runnable](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)

### 연결 개념
`RunnableSequence`, 인터페이스와 다형성, LangGraph

### 확인 질문

**Q1. [기본]** `chain = prompt | llm | StrOutputParser()`를 실행하면 LLM이 호출되나요?
<details><summary>모범 답안</summary>

아니다. `RunnableSequence` 객체를 조립할 뿐이다. `invoke` 같은 실행 메서드를 불러야 호출된다.

**핵심 키워드:** 조립과 실행의 분리, `RunnableSequence`
</details>

**Q2. [이해]** 체인에서 `stream()`이나 `batch()`도 바로 쓸 수 있는 이유는 무엇인가요?
<details><summary>모범 답안</summary>

체인도 `Runnable`이라 같은 메서드를 제공하기 때문이다. 체인에서 부른 방식에 맞춰 각 단계를 실행한다.

**핵심 키워드:** 공통 인터페이스, 체인도 `Runnable`
</details>

**Q3. [꼬리 질문]** `StrOutputParser()` 뒤에 전체 문자열을 가공하는 일반 함수를 붙이고 `stream()`을 부르면 어떻게 되나요?
<details><summary>모범 답안</summary>

함수가 전체 입력을 받아야 하므로 답변이 모두 모일 때까지 기다린 뒤 결과가 나온다. 한 글자씩 보여 주는 효과가 사라진다.

**핵심 키워드:** 전체 입력 대기, `RunnableLambda`
</details>

---

## 2. 체인의 데이터 흐름과 타입 변화 (Data Flow in a Chain)

**분류:** 부족했던 개념 · **대화 맥락:** "`AIMessage`는 `prompt.invoke` 실행 결과와 같은 건가?"라고 질문
**태그:** `#AI` · **이해도:** 🔴 · **복습:** 2026-12-29 → 2026-12-31 → 2027-01-04

### 한 줄 정의
체인에 넣은 딕셔너리는 프롬프트에서 `ChatPromptValue`, 모델에서 `AIMessage`, `StrOutputParser`에서 문자열로 차례로 바뀐다.

### 30초 면접 답변
> "체인에 딕셔너리를 넣으면 프롬프트 템플릿이 값을 채워 `ChatPromptValue`를 만듭니다. 이건 모델에게 보낼 질문이고, 아직 모델을 호출하기 전이에요. 모델은 이걸 받아 답변인 `AIMessage`를 돌려줍니다. 여기에는 본문 외에 토큰 사용량이나 모델 정보도 들어 있습니다. 마지막에 `StrOutputParser`를 붙이면 본문 텍스트만 문자열로 나옵니다."

### 깊이 파기
- **단계별 타입**

| 단계 | 받는 것 | 내보내는 것 |
|---|---|---|
| `to_prompt_values` | `dict` (원본 메뉴) | `dict` (`name`, `price` 등) |
| `promo_prompt` | `dict` | `ChatPromptValue` |
| `llm` | `ChatPromptValue` | `AIMessage` (`stream`이면 `AIMessageChunk`) |
| `StrOutputParser()` | `AIMessage` | 문자열 |

- **`AIMessage`의 구성:** `content`(본문), `response_metadata`(모델 정보), `usage_metadata`(토큰 사용량). `content`는 모델과 설정에 따라 문자열이거나 `[{"type": "text", "text": "..."}]` 같은 리스트다. `StrOutputParser`와 `.text`는 두 경우 모두 텍스트를 꺼낸다.
- **일반 함수 연결:** 옆에 `Runnable`이 있으면 일반 함수는 자동으로 `RunnableLambda`가 된다. 그래서 `to_prompt_values | hashtag_prompt`도 동작한다.
- **트레이드오프:** `StrOutputParser`를 붙이면 편하지만 토큰 사용량 같은 정보는 버려진다. 비용을 기록하려면 `AIMessage`를 직접 받는다.
- **참고:** langchain-core 1.7.3에서 파서 결과의 타입 이름은 `TextAccessor`로 나온다. `str`을 상속하므로 문자열로 쓰면 된다.

### 비교: `ChatPromptValue` vs `AIMessage`

| 항목 | `ChatPromptValue` | `AIMessage` |
|---|---|---|
| 만드는 곳 | `prompt.invoke()` | `llm.invoke()` |
| 의미 | 모델에게 보낼 질문 | 모델이 보낸 답변 |
| LLM 호출과 비용 | 없음 | 있음 |

### 예시 (오늘 대화에서)
```python
value = menus[0]
for step in promo_chain.steps:
    value = step.invoke(value)
    print(type(step).__name__, "→", type(value).__name__)
# RunnableLambda → dict
# ChatPromptTemplate → ChatPromptValue
# ChatOpenAI → AIMessage
# StrOutputParser → TextAccessor (str의 한 종류)
```

### 내가 헷갈렸던 점
- 처음 생각: `prompt.invoke()`의 결과가 `AIMessage`다. `chain.invoke()`의 인자가 `to_prompt_values`다.
- 실제: `prompt.invoke()`는 `ChatPromptValue`를 만들 뿐이다. 인자는 `menus[0]`이고, `to_prompt_values`는 그 인자를 받는 **첫 번째 단계**다.
- 왜 헷갈렸나: 모든 단계의 메서드 이름이 `invoke`로 같아서 무엇을 부르는지 구분하기 어렵다.

### 내 경험 (STAR)
> 예상 질문: "LLM 응답을 다루면서 어려웠던 점이 있나요?"

`prompt | llm` 체인의 결과를 출력했더니 답변 텍스트가 아니라 메타데이터가 섞인 객체가 나왔습니다(S). 화면에 쓸 문자열만 필요했습니다(T). 각 단계의 출력 타입을 정리해 모델이 `AIMessage`를 돌려준다는 것을 파악하고, 이후 체인에는 끝에 `StrOutputParser`를 붙였습니다(A). 해시태그 체인이 문자열을 바로 반환했습니다(R).

### 나는 이렇게 설명했다
<!-- 위 답변을 보지 않고 내 말로 써 보기. 다 쓰면 "내가 쓴 설명 첨삭해줘"라고 요청 -->
>

### 공식 문서
[LangChain - Messages](https://docs.langchain.com/oss/python/langchain/messages)

### 연결 개념
토큰 사용량과 비용, 구조화된 출력(Structured Output), 스트리밍

### 확인 질문

**Q1. [기본]** `prompt.invoke()`와 `llm.invoke()`의 결과는 각각 무엇인가요?
<details><summary>모범 답안</summary>

`prompt.invoke()`는 모델에게 보낼 `ChatPromptValue`, `llm.invoke()`는 모델의 답변인 `AIMessage`를 돌려준다. LLM은 뒤쪽에서만 호출된다.

**핵심 키워드:** 보낼 질문, 받은 답변, LLM 호출 여부
</details>

**Q2. [이해]** `StrOutputParser`는 무엇을 꺼내고 무엇을 버리나요?
<details><summary>모범 답안</summary>

본문 텍스트만 꺼내고 `response_metadata`, `usage_metadata` 같은 부가 정보는 버린다.

**핵심 키워드:** 본문 텍스트, 메타데이터
</details>

**Q3. [꼬리 질문]** 변수가 두 개 이상인 템플릿에 딕셔너리가 아닌 값을 넣으면 어떻게 되나요? 변수가 하나라면요?
<details><summary>모범 답안</summary>

두 개 이상이면 어느 변수에 넣을지 알 수 없어 `TypeError`가 난다. 하나뿐이면 에러 없이 그 변수에 값이 들어간다. 그래서 `llm | prompt`처럼 순서를 잘못 연결해도 변수가 하나면 `AIMessage` 객체를 글자로 바꾼 내용이 프롬프트에 들어가 버린다.

**핵심 키워드:** 매핑 타입, 변수가 하나일 때의 예외, 조용한 오류
</details>

---

## 3. `ChatPromptTemplate`과 플레이스홀더 (Prompt Template & Placeholder)

**분류:** 부족했던 개념 · **대화 맥락:** `("human", "question")`으로 중괄호를 빠뜨리고, `{descripton}`·`{descriptopn}` 오타로 `KeyError`를 겪은 뒤 "왜 중괄호인가?"라고 질문
**태그:** `#AI` `#Python` · **이해도:** 🔴 · **복습:** 2026-12-29 → 2026-12-31 → 2027-01-04

### 한 줄 정의
프롬프트의 고정된 틀에 `{변수명}`으로 빈자리를 만들어 두고, 실행할 때 딕셔너리로 값을 채우는 객체다.

### 30초 면접 답변
> "프롬프트 템플릿은 프롬프트의 틀과 입력값을 분리하는 도구입니다. 문자열 안에 `{name}`처럼 자리를 비워 두고, `invoke`할 때 딕셔너리로 값을 넣어요. f-string은 그 줄이 실행되는 순간 값이 채워지지만, 템플릿은 나중에 채우기 때문에 재사용할 수 있습니다. 필요한 변수를 알고 있어서, 빠진 값이 있으면 LLM을 호출하기 전에 에러를 냅니다."

### 깊이 파기
- **동작 원리:** `from_messages()`가 문자열에서 `{변수명}`을 찾아 `input_variables`에 저장한다. `invoke()`는 이 이름을 딕셔너리의 키와 맞춰 값을 넣는다.
- **키가 모자랄 때와 남을 때:** 모자라면 `KeyError`가 난다. 남으면 무시한다. 그래서 `to_prompt_values` 하나를 변수가 4개인 홍보 문구와 2개인 해시태그에 함께 쓸 수 있다.
- **중괄호 글자 자체를 쓰려면:** `{{ }}`처럼 두 번 쓴다. 프롬프트에 JSON 예시를 넣을 때 필요하다.
- **조용한 오류:** 중괄호를 빠뜨리면 에러 없이 "question"이라는 글자가 그대로 전달된다. `print(prompt.input_variables)`로 확인하는 것이 가장 빠르다.

### 비교: f-string vs 프롬프트 템플릿

| 항목 | `f"메뉴 : {name}"` | `"메뉴 : {name}"` (템플릿) |
|---|---|---|
| 값이 채워지는 시점 | 그 줄이 실행될 때 | `invoke()`할 때 |
| 값이 없으면 | `NameError` | LLM 호출 전에 `KeyError` |
| 재사용 | 매번 새로 만듦 | 틀 하나를 계속 사용 |

SQL을 문자열로 이어 붙이는 것과 `PreparedStatement`에 파라미터를 넣는 것의 차이와 비슷하다. 다만 템플릿은 프롬프트 인젝션(Prompt Injection)을 막아 주지 않는다.

### 예시 (오늘 대화에서)
```python
("human", "question")     # ❌ 에러 없이 "question"이라는 글자를 보냄
("human", "{question}")   # ✅ 값이 들어갈 자리

("human", "설명 : {descripton}")   # ❌ 키 "description"과 이름이 달라 KeyError
```

```
Expected: ['allergens', 'descripton', 'name', 'price']    ← 템플릿이 요구한 변수
Received: ['name', 'price', 'description', 'allergens']   ← 실제로 받은 키
```

### 내가 헷갈렸던 점
- 처음 생각: 변수 이름만 적으면 값이 들어간다. `{}`가 왜 필요한지 모르겠다.
- 실제: 중괄호가 있어야 글자와 변수 자리를 구분한다. 파이썬의 문자열 포맷 문법을 따른 것이다.
- 왜 헷갈렸나: 같은 중괄호가 따옴표 **밖**에서는 딕셔너리, **안**에서는 플레이스홀더라서 모양만으로는 구분되지 않는다.

### 내 경험 (STAR)
> 예상 질문: "프롬프트를 다루면서 겪은 오류를 어떻게 해결했나요?"

홍보 문구 체인을 실행했더니 `KeyError`가 났습니다(S). 데이터 가공 함수와 프롬프트 중 어디가 잘못됐는지 찾아야 했습니다(T). 에러 메시지의 `Expected`와 `Received`를 비교해 데이터는 정상이고 템플릿의 변수 이름이 `{descripton}`으로 잘못됐다는 것을 확인해 고쳤습니다(A). 이후 체인이 정상 동작했고, LLM을 부르기 전에 난 에러라 호출 비용도 들지 않았습니다(R).

### 나는 이렇게 설명했다
<!-- 위 답변을 보지 않고 내 말로 써 보기. 다 쓰면 "내가 쓴 설명 첨삭해줘"라고 요청 -->
>

### 공식 문서
[LangChain Reference - ChatPromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate)

### 연결 개념
f-string과 `str.format()`, `PreparedStatement`, 프롬프트 인젝션

### 확인 질문

**Q1. [기본]** f-string 대신 프롬프트 템플릿을 쓰는 이유는 무엇인가요?
<details><summary>모범 답안</summary>

틀과 값을 분리해 재사용할 수 있고, 빠진 변수를 LLM 호출 전에 찾아 주며, `Runnable`이라 `|`로 바로 연결할 수 있다.

**핵심 키워드:** 틀과 값의 분리, 사전 검증, `Runnable`
</details>

**Q2. [이해]** `("human", "question")`으로 쓰면 왜 에러가 나지 않나요? 어떻게 찾을 수 있나요?
<details><summary>모범 답안</summary>

중괄호가 없으면 평범한 글자라서 필요한 변수로 등록되지 않고, 딕셔너리에 남는 `question` 키는 무시된다. `input_variables`를 출력하거나 `to_messages()`로 완성된 메시지를 보면 찾을 수 있다.

**핵심 키워드:** 일반 글자, 남는 키 무시, `input_variables`
</details>

**Q3. [꼬리 질문]** 프롬프트에 `{"name": "라떼"}` 같은 JSON 예시를 넣으려면 어떻게 하나요?
<details><summary>모범 답안</summary>

`{{"name": "라떼"}}`처럼 중괄호를 두 번 쓴다. 한 번만 쓰면 그 안의 내용을 변수로 해석한다.

**핵심 키워드:** 이스케이프, `{{ }}`
</details>

---

## 4. `MessagesPlaceholder`와 대화 기록 (Chat History)

**분류:** 새로 알게 된 개념 · **대화 맥락:** 땅콩 알레르기 대화 기록을 프롬프트에 넣는 실습
**태그:** `#AI` · **이해도:** 🟡 · **복습:** 2027-01-04

**한 줄 정의:** 프롬프트 템플릿 안에서 문자열 하나가 아니라 메시지 리스트가 통째로 들어갈 자리다.

**30초 면접 답변:** "LLM API는 기본적으로 이전 대화를 기억하지 않아서, 앱이 대화 기록을 매번 함께 보내야 합니다. 대화가 길어질수록 메시지 개수가 달라지기 때문에 문자열 변수 하나로는 넣기 어려워요. `MessagesPlaceholder("history")`를 시스템 메시지와 현재 질문 사이에 두면 그 자리에 메시지들이 순서대로 들어갑니다. 예를 들어 앞에서 말한 알레르기를 기억하는 것처럼 답할 수 있습니다."

**공식 문서:** [LangChain Reference - MessagesPlaceholder](https://reference.langchain.com/python/langchain-core/prompts/chat/MessagesPlaceholder)

### 확인 질문

**Q1. [기본]** `{question}`과 `MessagesPlaceholder("history")`에는 각각 무엇이 들어가나요?
<details><summary>모범 답안</summary>

`{question}`에는 메시지 하나의 일부가 될 문자열이, `MessagesPlaceholder`에는 `HumanMessage`, `AIMessage` 등이 담긴 리스트가 들어간다.

**핵심 키워드:** 문자열, 메시지 리스트
</details>

**Q2. [꼬리 질문]** 대화 기록을 계속 전부 보내면 어떤 문제가 생기나요?
<details><summary>모범 답안</summary>

입력 토큰이 늘어 비용과 응답 시간이 커지고, 결국 모델이 받을 수 있는 길이를 넘는다. 최근 대화만 남기거나 오래된 내용을 요약한다.

**핵심 키워드:** 토큰 비용, 컨텍스트 길이, 자르기와 요약
</details>

---

## 5. `RunnableParallel` vs `batch` (Parallel Execution)

**분류:** 새로 알게 된 개념 · **대화 맥락:** 홍보 문구와 해시태그를 동시에 만들고, 한국어·영어 안내 카드에 적용하는 방법을 스스로 제안
**태그:** `#AI` · **이해도:** 🟡 · **복습:** 2027-01-04

**한 줄 정의:** `RunnableParallel`은 입력 하나를 여러 체인에 동시에 넣어 결과를 딕셔너리로 묶고, `batch`는 여러 입력을 체인 하나로 처리한다.

**30초 면접 답변:** "`RunnableParallel`은 같은 입력으로 여러 결과가 필요할 때 씁니다. 메뉴 하나로 홍보 문구와 해시태그를 동시에 만들면, 두 LLM의 대기 시간이 겹쳐서 전체 시간이 줄어요. 결과는 지정한 이름을 키로 하는 딕셔너리로 나옵니다. 반대로 메뉴 여러 개를 같은 체인으로 처리하려면 `batch`를 씁니다. 다만 병렬로 해도 LLM 호출 횟수와 비용은 줄지 않습니다."

**언제 쓰지 않나:** 앞 결과가 뒤에 필요하면 순차 체인을 쓴다. 한국어와 영어 카드를 병렬로 만들면 서로의 결과를 모르므로 정확한 번역이 되지는 않는다.

**공식 문서:** [LangChain Reference - RunnableParallel](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel)

### 확인 질문

**Q1. [기본]** `RunnableParallel(promo=promo_chain, hashtag=hashtag_chain)`의 결과는 어떤 모양인가요?
<details><summary>모범 답안</summary>

`{"promo": "...", "hashtag": "..."}` 딕셔너리다. 키워드 인자의 이름이 키가 된다.

**핵심 키워드:** 딕셔너리, 인자 이름이 키
</details>

**Q2. [이해]** 병렬로 실행하면 시간과 비용은 각각 어떻게 되나요?
<details><summary>모범 답안</summary>

시간은 대체로 가장 느린 체인에 가까워진다. LLM 호출 횟수는 같으므로 비용은 줄지 않는다.

**핵심 키워드:** 대기 시간 겹침, 호출 횟수는 동일
</details>

**Q3. [응용]** 메뉴 3개의 한국어·영어 카드를 한 번에 만들려면 어떻게 하고, LLM은 몇 번 호출되나요?
<details><summary>모범 답안</summary>

두 언어 체인을 `RunnableParallel`로 묶고 `batch(menus[:3])`를 부른다. 3 × 2 = 6번 호출된다.

**핵심 키워드:** 조합, 6번
</details>

---

## 6. `with_fallbacks()` (Fallback)

**분류:** 질문한 내용 · **대화 맥락:** `safe_hashtag_chain.invoke()`가 빈 문자열만 반환해 어디를 고쳐야 하는지 질문
**태그:** `#AI` `#설계` · **이해도:** 🟡 · **복습:** 2027-01-04

**한 줄 정의:** 원래 `Runnable`이 예외를 내면 미리 지정한 대체 `Runnable`을 순서대로 실행하는 장치다.

**30초 면접 답변:** "외부 LLM은 시간 초과나 장애가 날 수 있습니다. 병렬 체인에서는 하나만 실패해도 전체가 예외로 끝나고 성공한 결과까지 받을 수 없어요. 그래서 없어도 되는 부분에 `with_fallbacks`를 붙여 빈 문자열이나 다른 모델의 답으로 대신합니다. 홍보 문구는 필수, 해시태그는 선택이라면 해시태그에만 붙이는 식입니다."

**헷갈렸던 점:** 결과가 `''`라서 고장으로 보임 → `timeout=0.001`로 일부러 실패시켰고, 지정한 대체 값이 정상적으로 나온 것이다.

**공식 문서:** [LangChain Reference - RunnableWithFallbacks](https://reference.langchain.com/python/langchain-core/runnables/fallbacks/RunnableWithFallbacks)

### 확인 질문

**Q1. [이해]** 병렬 체인 중 하나가 실패하면 성공한 체인의 결과는 받을 수 있나요?
<details><summary>모범 답안</summary>

받을 수 없다. 전체 호출이 예외로 끝난다. 실패해도 되는 체인에 fallback을 붙이면 나머지 결과를 받을 수 있다.

**핵심 키워드:** 전체 예외, 부분 실패 허용
</details>

**Q2. [꼬리 질문]** 모든 체인에 빈 문자열 fallback을 붙이면 무엇이 문제인가요?
<details><summary>모범 답안</summary>

장애가 나도 겉으로는 정상처럼 보여 발견이 늦어진다. 필수 결과에는 다른 모델 같은 의미 있는 대안을 쓰고, 실패는 로그나 추적으로 남겨야 한다.

**핵심 키워드:** 숨겨진 장애, 관찰 가능성, 필수와 선택의 구분
</details>

---

## 7. 이름을 찾는 시점과 객체 참조 (Name Resolution & Object Reference)

**분류:** 새로 알게 된 개념 · **대화 맥락:** `ask()`를 정의할 때는 괜찮다가 호출할 때 `NameError`가 났고, 템플릿을 고칠 때 체인도 다시 만들어야 했음
**태그:** `#Python` · **이해도:** 🟡 · **복습:** 2027-01-04

**한 줄 정의:** 함수 안의 전역 이름은 호출할 때마다 찾지만, 이미 만든 객체는 만들 때 받은 객체를 계속 가리킨다.

**30초 면접 답변:** "파이썬은 함수를 정의할 때 본문의 전역 이름을 확인하지 않고, 호출할 때 찾습니다. 그래서 `prompt`가 없어도 `ask` 함수는 정의되고, 호출할 때 `NameError`가 나요. 반대로 `chain = prompt | llm`은 그 순간의 `prompt` 객체를 저장합니다. 나중에 `prompt`라는 이름에 새 객체를 넣어도 체인은 예전 객체를 쓰기 때문에 체인도 다시 만들어야 합니다."

**헷갈렸던 점:** 노트북에 코드가 적혀 있으면 쓸 수 있다고 생각하기 쉽다 → 그 셀을 **실행해야** 커널에 이름이 생기고, 커널을 재시작하면 모두 사라진다.

**공식 문서:** [Python - Execution model](https://docs.python.org/3/reference/executionmodel.html)

### 확인 질문

**Q1. [이해]** `ask()`가 쓰는 `prompt`를 새로 정의하면 `ask()`도 다시 정의해야 하나요? `chain`은요?
<details><summary>모범 답안</summary>

`ask()`는 호출할 때 `prompt`를 찾으므로 다시 정의하지 않아도 된다. `chain`은 만들 때의 객체를 갖고 있으므로 다시 만들어야 한다.

**핵심 키워드:** 호출 시점, 객체 참조, 재할당
</details>

**Q2. [꼬리 질문]** 주피터에서 오타가 있는데도 에러 없이 이상한 값이 나올 수 있는 이유는 무엇인가요?
<details><summary>모범 답안</summary>

예전에 실행한 셀의 변수가 커널에 남아 있기 때문이다. `for i, steop in ...`에서 `step`을 쓰면 남아 있던 예전 `step`이 사용될 수 있다. 커널을 재시작하고 처음부터 실행하면 드러난다.

**핵심 키워드:** 커널 상태, 남은 변수, 재시작 후 전체 실행
</details>

---

## 8. `config`와 LangSmith 추적 (RunnableConfig & Tracing)

**분류:** 새로 알게 된 개념 · **대화 맥락:** `config`를 `cofig`로 써서 OpenAI SDK에서 `TypeError`가 발생
**태그:** `#AI` `#인프라` · **이해도:** 🟡 · **복습:** 2027-01-04

**한 줄 정의:** `config`는 체인 실행에 이름, 태그, 메타데이터 같은 부가 정보를 붙이는 인자이고, LangSmith는 이를 이용해 실행 기록을 찾고 분석한다.

**30초 면접 답변:** "LLM 앱은 같은 입력에도 답이 달라질 수 있어서 실행 기록을 남기는 것이 중요합니다. LangSmith는 각 단계의 입력, 출력, 걸린 시간을 추적해요. `config`에 `run_name`, `tags`, `metadata`를 넣으면 프롬프트 버전이나 요청 ID로 기록을 찾을 수 있습니다. LangChain 밖의 일반 함수는 `@traceable`을 붙여 추적합니다."

**헷갈렸던 점:** `cofig` 오타인데 왜 OpenAI에서 에러가 났나 → `invoke`가 모르는 인자를 `**kwargs`로 받아 모델 옵션으로 넘기기 때문이다. `run_name`은 문자열, `tags`는 리스트, `metadata`는 딕셔너리다.

**공식 문서:** [LangSmith - Custom instrumentation](https://docs.langchain.com/langsmith/annotate-code)

### 확인 질문

**Q1. [기본]** `tags`와 `metadata`는 어떻게 다르게 쓰나요?
<details><summary>모범 답안</summary>

`tags`는 `prompt-v1`처럼 분류용 라벨 목록이고, `metadata`는 `request_id`처럼 키와 값이 있는 정보다.

**핵심 키워드:** 라벨, 키-값
</details>

**Q2. [꼬리 질문]** `**kwargs`를 받는 함수에서 인자 이름 오타가 위험한 이유는 무엇인가요?
<details><summary>모범 답안</summary>

함수가 오타를 바로 거부하지 않고 받아들인다. 다른 곳에서 뒤늦게 에러가 나거나, 아무도 검사하지 않으면 설정이 조용히 무시된다.

**핵심 키워드:** 늦은 실패, 조용히 무시됨
</details>

---

## 종합 질문

**Q. 메뉴 정보로 홍보 문구(필수)와 해시태그(선택)를 만드는 기능을 설계해 보세요. 응답은 빨라야 하고, 해시태그가 실패해도 홍보 문구는 보여야 합니다.**
<details><summary>모범 답안</summary>

메뉴 원본을 프롬프트 변수에 맞게 바꾸는 함수를 만들고, 용도별로 `함수 | 프롬프트 | 모델 | StrOutputParser()` 체인을 두 개 만든다. 입력이 같으므로 `RunnableParallel`로 묶어 대기 시간을 줄인다. 해시태그 체인에만 `with_fallbacks()`로 빈 문자열을 지정해 실패가 전체로 번지지 않게 한다. `config`의 태그와 메타데이터로 프롬프트 버전과 요청 ID를 남겨 실패를 추적한다.
</details>

**Q. 체인이 에러 없이 실행되는데 답변이 질문과 상관없이 나옵니다. 어떤 순서로 확인하겠습니까?**
<details><summary>모범 답안</summary>

① `prompt.input_variables`로 중괄호가 빠진 변수가 있는지 본다. ② `prompt.invoke(값).to_messages()`로 모델에 실제로 보낼 메시지를 확인한다. ③ 템플릿을 고친 뒤 체인을 다시 만들었는지 확인한다. ④ LangSmith에서 각 단계의 입력과 출력을 본다. ①~③은 LLM을 호출하지 않아 비용이 들지 않는다.
</details>

---

## 다음에 할 것
- [ ] 2026-12-29 🔴 복습: LCEL `|`와 실행 메서드, 체인의 타입 변화, `ChatPromptTemplate`
- [ ] 2026-12-31 🔴 복습: 위와 같은 3개
- [ ] 2027-01-04 🔴 복습: 위와 같은 3개 / 🟡 점검: `MessagesPlaceholder`, `RunnableParallel`, `with_fallbacks()`, 이름을 찾는 시점, `config`와 LangSmith
- [ ] 한국어·영어 안내 카드 연습문제 완성하고 실행하기
- [ ] 노트북 3-3의 `stream()`, `batch()` 셀 채우기
- [ ] "나는 이렇게 설명했다" 칸 채우고 첨삭받기
- [ ] 더 알아볼 것: 구조화된 출력(Structured Output), 프롬프트 인젝션, LangGraph
