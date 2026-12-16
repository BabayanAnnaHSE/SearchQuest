"""Учебный интерфейс SearchQuest. Вопросы и пояснения поступают только из API."""
import os
import random
from urllib.parse import urlparse

import requests
import streamlit as st

API = os.getenv('SQ_API_URL', 'http://127.0.0.1:8000').rstrip('/')
LABELS = {'correct': ('Верно', 2), 'partial': ('Частично верно', 1), 'incorrect': ('Неверно', 0)}
ICONS = {'Общие правила и безопасность': '🛡️', 'Навигаторы': '🧭', 'Первая помощь и эвакуация': '⛑️'}
WARNING = 'Учебный прототип, не официальный сервис отряда. Оценка ИИ предварительная и может быть ошибочной. Не использовать на реальных ПСР, для медицинских решений или аттестации.'


def api(path, payload=None):
    response = (requests.get(API + path, timeout=(5, 180)) if payload is None else
                requests.post(API + path, json=payload, timeout=(5, 180)))
    response.raise_for_status()
    return response.json()


def start(items):
    st.session_state.quest = random.sample(items, len(items))
    st.session_state.history = []
    st.session_state.review = None
    st.session_state.screen = 'play'
    st.session_state.session_id += 1
    st.rerun()


def home():
    st.session_state.screen = 'home'
    st.rerun()


def source(result):
    st.markdown('**Источник материала**')
    st.write(result['source'])
    st.caption(result['source_section'])
    u = urlparse(result['source'])
    if u.scheme in ('http', 'https') and u.netloc:
        st.link_button('Открыть источник', result['source'])


def review(result):
    label, points = LABELS[result['prediction']]
    st.info(f'Предварительная оценка модели: {label} · +{points} балл(а)')

    # Отображаем ответ пользователя
    st.markdown('**Твой ответ**')
    st.text(result.get('user_answer', 'Ответ не сохранён'))

    # Отображаем эталонный ответ
    st.markdown('**Эталонный ответ из банка заданий**')
    st.write(result['reference_answer'])

    if result['explanation'] != result['reference_answer']:
        st.markdown('**Пояснение**')
        st.write(result['explanation'])

    source(result)

    st.caption(
        f"Модель v{result['model_version']} · "
        f"Quality Gate: {result['quality_gate']} · "
        f"ID: {result['request_id']}"
    )


def main():
    st.set_page_config(page_title='SearchQuest | Учебный тренажёр', page_icon='🧭', layout='centered')
    st.markdown('''<style>
    .sq-hero {background:#202a30;border-left:7px solid #ff9418;border-radius:14px;padding:26px 28px;margin-bottom:18px;color:#fff;}
    .sq-kicker {color:#ffad43;font-size:12px;letter-spacing:2px;font-weight:700;}
    .sq-title {font-size:44px;font-weight:800;line-height:1.2;margin:8px 0;}
    .sq-sub {color:#dce4e8;font-size:16px;}
    div[data-testid="stMetric"] {background:#26343d;border-radius:12px;padding:14px;}
    div[data-testid="stMetric"] label, div[data-testid="stMetricValue"] {color:#fff;}
    </style><div class="sq-hero"><div class="sq-kicker">SEARCH & RESCUE / TRAINING LAB</div><div class="sq-title">Search<span style="color:#ff9418">Quest</span></div><div class="sq-sub">Учебные ситуации. Твои решения. Разбор по источникам.</div></div>''', unsafe_allow_html=True)
    st.warning(WARNING)
    for key, value in {'screen':'home', 'quest':[], 'history':[], 'review':None, 'session_id':0}.items():
        if key not in st.session_state:
            st.session_state[key] = value
    s = st.session_state
    with st.sidebar:
        st.title('SearchQuest')
        st.caption('Индивидуальный учебный проект')
        if st.button('Главное меню', use_container_width=True):
            home()
        if st.button('Проверить сервис', use_container_width=True):
            try:
                info = api('/version')
                st.success(f"API доступен · модель v{info['version']}")
                st.write('Режим:', info['mode'])
                st.write('Quality Gate:', info['quality_gate'])
            except (requests.RequestException, ValueError, KeyError):
                st.error('Не удалось получить сведения о модели.')
        st.caption('Баллы: 2 / 1 / 0. Не являются оценкой квалификации.')
    if s.screen == 'home':
        try:
            items = api('/scenarios')
        except (requests.RequestException, ValueError):
            st.error('API недоступен. Проверь контейнер FastAPI и повтори запрос.')
            if st.button('Повторить подключение'):
                st.rerun()
            return
        st.subheader('Выбери направление подготовки')
        st.caption('Случайный порядок заданий, свободный ответ и разбор после каждого вопроса.')
        for category in dict.fromkeys(x['category'] for x in items):
            group = [x for x in items if x['category'] == category]
            with st.container(border=True):
                st.markdown(f"### {ICONS.get(category, '📍')} {category}")
                st.caption(f'{len(group)} заданий · до {2*len(group)} условных баллов')
                if st.button('Начать тренировку', key='start_'+category, use_container_width=True, type='primary'):
                    start(group)
        if items and st.button(f'Смешанная тренировка · {len(items)} заданий', use_container_width=True):
            start(items)
        return
    n = len(s.quest)
    done = len(s.history)
    score = sum(LABELS[x['prediction']][1] for x in s.history)
    a,b,c = st.columns(3)
    a.metric('Пройдено', f'{done}/{n}')
    b.metric('Условные баллы', f'{score}/{2*n}')
    c.metric('Прогресс', f'{round(100*done/n)}%')
    st.progress(done/n)
    if s.screen == 'finish':
        st.subheader('Тренировка завершена')
        st.write('Предварительные результаты модели:')
        for label,(title,_) in LABELS.items():
            st.write(f'{title}: {sum(x["prediction"] == label for x in s.history)}')
        st.caption('Результаты не подтверждают готовность к поисковым работам.')
        for i, result in enumerate(s.history):
            with st.expander(f'{i+1}. {s.quest[i]["question"]}'):
                review(result)
        if st.button('Новая тренировка', type='primary', use_container_width=True):
            home()
        return
    if s.review is not None:
        st.subheader(f'Разбор задания {done} из {n}')
        st.write(s.quest[done-1]['question'])
        review(s.review)
        if st.button('Завершить тренировку' if done == n else 'Следующее задание →', type='primary', use_container_width=True):
            s.review = None
            if done == n:
                s.screen = 'finish'
            st.rerun()
        return
    item = s.quest[done]
    st.caption(f"{ICONS.get(item['category'], '📍')} {item['category']} · {item['scenario_id']}")
    st.subheader(f'Задание {done+1} из {n}')
    st.markdown('**Ситуация / вопрос**')
    st.write(item['question'])
    with st.form(key=f'answer_{s.session_id}_{done}'):
        answer = st.text_area('Твой ответ', max_chars=2000, height=140, placeholder='Опиши, как бы ты поступила или поступил…')
        submitted = st.form_submit_button('Проверить ответ', type='primary', use_container_width=True)
    if submitted:
        if not answer.strip():
            st.warning('Напиши ответ перед проверкой.')
            return
        try:
            with st.spinner('Модель анализирует ответ…'):
                result = api('/predict', {'scenario_id':item['scenario_id'], 'answer':answer.strip()})
            if result['prediction'] not in LABELS or result['scenario_id'] != item['scenario_id']:
                raise ValueError('Unexpected prediction')
        except (requests.RequestException, ValueError, KeyError):
            st.error('Не удалось проверить ответ. Проверь доступность API и попробуй снова. Баллы не изменены.')
            return
        # Сохраняем ответ пользователя для последующего разбора
        result['user_answer'] = answer.strip()

        s.history.append(result)
        s.review = result
        st.rerun()    

        s.history.append(result)
        s.review = result
        st.rerun()


if __name__ == '__main__':
    main()
