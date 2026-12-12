{{- define "clipmind.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "clipmind.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{- define "clipmind.selector" -}}
app.kubernetes.io/name: {{ .root.Chart.Name }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end -}}

{{- define "clipmind.image" -}}
{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end -}}

{{- define "clipmind.scheme" -}}
{{ if .Values.ingress.tls.enabled }}https{{ else }}http{{ end }}
{{- end -}}

{{/* Environment shared by every app container: ConfigMap + Secret. */}}
{{- define "clipmind.env" -}}
envFrom:
  - configMapRef:
      name: {{ include "clipmind.fullname" . }}-config
  - secretRef:
      name: {{ .Values.secrets.existingSecret }}
{{- end -}}

{{/* Wait for the database (and, with migrated=true, for the newest migration). */}}
{{- define "clipmind.waitForDb" -}}
- name: wait-for-db
  image: {{ include "clipmind.image" .root }}
  imagePullPolicy: {{ .root.Values.image.pullPolicy }}
  command: ["clipmind", "wait-for-db", "--timeout", "900"{{ if .migrated }}, "--migrated"{{ end }}]
  {{- include "clipmind.env" .root | nindent 2 }}
  securityContext: {{- toYaml .root.Values.securityContext | nindent 4 }}
  resources:
    requests: {cpu: 10m, memory: 64Mi}
    limits: {memory: 192Mi}
{{- end -}}

{{/* Pod-level settings shared by the app workloads. */}}
{{- define "clipmind.podCommon" -}}
{{- with .Values.imagePullSecrets }}
imagePullSecrets: {{- toYaml . | nindent 2 }}
{{- end }}
securityContext: {{- toYaml .Values.podSecurityContext | nindent 2 }}
automountServiceAccountToken: false
{{- end -}}
