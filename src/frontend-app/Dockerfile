# ResearchPulse – frontend (static HTML/JS served by nginx, proxies /api to the api container)
FROM nginx:1.27-alpine
COPY src/frontend-app/nginx.conf /etc/nginx/conf.d/default.conf
COPY src/frontend-app/index.html src/frontend-app/app.js src/frontend-app/styles.css /usr/share/nginx/html/
EXPOSE 80
